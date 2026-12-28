# Constrained Python Qwen decode transfers

Host-row embedding lookup and a bounded output-head buffer cut the actual Python Qwen3 8B BF16 run from 23.640 to 16.399 seconds at the 12 GiB AIMDO target, with unchanged constrained-control tokens. At sampled peaks near 13,000 MiB, Python takes 16.737 seconds, retained Rust 23.035 seconds and llama.cpp 4.929 seconds. This improves the GPU-forward Python prototype; it does not make it competitive with llama.cpp's hybrid placement under this constraint.

These are the supplied matched 512-prompt plus 128-greedy outputs, actual model weights and the retained control binaries. All runs use exclusively claimed RipperPC GPU2. Changes remain in research tooling, not the model library or shared allocator. The [resident investigation](qwen_decode_experiment.md) and [transfer records](qwen_decode_transfer_results.json) distinguish this case from resident graph replay.

## The original 649.3 GB is mostly repeated reads of nonresident weights

Scoped counters in `ops.cast_modules_with_vbar` and `model_management.cast_to_gathered` reproduce the original trace's weight bytes. The trace includes the small host-row copies that the original gather counter does not intercept.

| Original traced HtoD traffic | Bytes per 512+128 generation | Explanation |
| --- | ---: | --- |
| Body matrices | 487,512,342,528 | Nonresident suffix read for every forward, plus the prefill/decode transition |
| Output head | 159,316,443,136 | All 1,244,659,712 bytes read 128 times |
| Full embedding table | 2,489,319,424 | Prefill and first decode each cast the entire table |
| Remaining embedding rows | 1,032,192 | 126 single-token rows of 8192 bytes |
| Total | 649,319,137,280 | Matches the retained CUDA trace |

The 36 body blocks have 13,891,534,848 bytes of large BF16 matrices. Original VBAR residency is 10,099,884,032 bytes, but an atomic matrix crossing its boundary must still stream in full. The usable resident matrix prefix is 10,083,106,816 bytes: 26 complete blocks and 48 MiB of block 26. Reading the remaining 3,808,428,032 bytes 128 times accounts for 487,478,788,096 bytes. Sorting trace copies between embedding/head boundaries locates an additional 16 MiB in prefill and 16 MiB in the first decode pass. A 16 MiB partial-matrix boundary cannot service an entire projection on this path. None of this is KV-cache traffic, and graph replay cannot skip these reads while those matrices compute on GPU.

Two parts are avoidable in this prototype. Embedding lookup needs only selected rows, not two full-table casts. More importantly, giant embedding/head casts consume staging space that could retain body matrices. Avoiding the giant casts raises body residency at almost unchanged total device use, reducing subsequent body transfers as well. Calling all 649 GB unavoidable would therefore be incorrect.

## Bounded staging removes 204.4 GB without changing the allocator

The embedding uses its existing `host_rows` implementation for both prefill and decode. The immutable output head remains pinned on host; a 16,384-row BF16 buffer copies each head chunk and runs ordinary PyTorch `linear`, including the final 4480-row tail. Every output logit is still computed. Only body layers and the final norm are offered to dynamic placement; the shared allocator and its residency checks are unchanged.

Separate staging diagnostics record two 1,258,291,200-byte cast buffers on the original path. Host-row lookup changes them to 1,258,291,200 and 385,875,968 bytes. Bounded-head eager fallback uses two 385,875,968-byte body cast buffers plus its explicit 134,217,728-byte head buffer. Compared with the original, that saves 1,610,612,736 staging bytes; the 12 GiB experiment retains 1,577,058,304 additional body bytes. The remaining 32 MiB is a residency-page difference, not an unexplained multi-gigabyte gain.

```{ .diff file="tools/qwen_decode_probe.py" }
// @annotation A vocabulary lookup transfers the requested rows rather than the entire table.
+        model.model.embed_tokens.forward = host_rows
// @annotation Bounded head staging leaves room for body weights instead of growing a full-head cast buffer.
+                weight = head_buffer[:rows.shape[0]]
+                weight.copy_(rows, non_blocking=True)
+                chunks.append(F.linear(x, weight))
```

| Python placement | AIMDO target, GiB | Warm seconds | Weight HtoD, GB | Body VBAR, GB | Sampled device peak, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original block graphs | 12.0 | 23.640 | 649.318 | 10.100 | 13,125 |
| Host embedding rows only | 12.0 | 20.003 | 543.716 | 10.972 | 13,069 |
| Host rows and bounded head | 12.0 | 16.399 | 444.932 | 11.677 | 13,103 |
| Host rows and bounded head, matched peak | 11.9 | 16.737 | 455.669 | 11.576 | 13,007 |

GB means decimal bytes; GiB is the budget input. Weight HtoD excludes the selected embedding rows. At 12 GiB the measured weight reduction is 204,386,336,768 bytes (31.5%), and wall time falls 30.6%. The row-only ablation explains about half the gain; simply claiming that skipping 2.5 GB explains the speedup would miss its effect on body residency.

The matched-peak trace totals exactly 455,674,421,248 bytes, agreeing with the scoped counter: six nonresident body blocks read once per token, the full head read once per token, and 5,234,688 bytes for 512 prompt rows plus 127 decode rows. The other 30 body blocks remain resident. Summed HtoD duration is 16.312 seconds. There are no duplicate matrix reads in that traced generation. These remaining bytes are necessary for this specific residency and GPU-compute placement, not a hardware lower bound: CPU computation, different residency, or quantization can avoid moving them.

Streaming and graph replay still coexist: 30 block captures and 3780 replays per request. Disabling graphs runs the same prototype eagerly in 21.102 seconds with zero captures/replays and exactly the same 455,674,421,248 transfer bytes and output tokens. Graphs remove dispatch cost; the bounded transfer path removes byte traffic.

## Matched device peaks favor Python over Rust, but llama.cpp remains faster

| Actual-model control | Placement input | Sampled peak, MiB | Warm 512+128, seconds | Engine setup, seconds | Cold 512+1, seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| Python bounded-head graphs | AIMDO 11.9 GiB | 13,007 | 16.737 | 2.149 | 3.241 |
| Rust managed BF16 | Budget 12.72 GiB | 12,961 | 23.035 | 2.305 | 3.174 |
| llama.cpp BF16, FP16 KV | 29 offloaded layers, 32 CPU threads | 13,001 | 4.929 | 2.142 | 0.367 |

The three peaks differ by at most 46 MiB (0.36%), including setup. These are one-second samples of total device use during exclusive claims, not allocator budgets or exact instantaneous process maxima. Rust settles around 12,705 MiB during decode. A second Rust point matches the steady-state use more closely: 13.02 GiB input, 13,073 MiB steady, 13,325 MiB peak, 21.214 seconds. Python is faster than both Rust points. Equal budget arguments would not match actual memory use: Rust at 12 GiB peaks at 12,215 MiB and takes 26.550 seconds.

The llama load log reports 28 body layers plus the output head offloaded to GPU, with eight body layers on CPU. That hybrid placement reads those layers from host memory for computation rather than transferring their weights on every decode step. The Python experiment keeps all body computation on GPU. No PyTorch CPU-body implementation was measured, and the evidence does not establish whether PyTorch CPU kernels alone can close this gap. No Rust forward or new native kernel is used by the Python prototype.

Warm medians use two post-warmup samples for Python/Rust and five for the final llama control. Setup is model construction/load in each harness, not whole-process startup; imports are outside the Python-model timer and inside the Rust engine timer. Each process first runs the 512+1 case repeatedly, then 512+128. The first 128-output request is therefore not an unprepared cold start: Python 16.829 seconds, Rust 23.037 seconds, llama 4.809 seconds. The constrained prototype has no separate whole-model graph-session capture cost: block capture is included in generation timing. Pinning the host head adds 1,244,659,712 host bytes and about 1.1 seconds to measured Python setup versus the original path.

## Token identity and eager fallback survive the transfer change

Every constrained Python row matches all 128 original fixed-KV control tokens and callbacks, including the eager fallback. Short output, a 256-token prompt, and a changed 512-token prompt match full-head eager references. Rust and llama each match all 128 tokens of their retained resident control in every constrained run. This is same-backend correctness: fixed-KV Python still differs from the original sliced-KV Python at output 102, and Rust/llama differ from original Python at output 20, as documented in the resident report. The transfer prototype does not resolve those preexisting numerical differences.

Maximum sampled temperature across these runs is 46 C; no hardware thermal slowdown was sampled and memory temperature was unavailable. Validation runs that allocate a full eager head are kept separate from the matched-footprint records. The probe does not support mutable weights or concurrent calls, and its pinned head snapshot must not outlive the immutable experiment model.

## Reproduction keeps the supplied installations read-only

The existing lane `run.sh` sets the supplied environment and records thermals. From the inference checkout, run it under the exclusive claim:

```bash copy Copy Python Probe
/home/kosin/comfy-vibe-station/tools/gpu-claim run \
  --thread T-01a2b9ed-5c12-7075-bd80-3cc8516997d2 \
  --purpose '2374 constrained Qwen reproduction' --gpu 2 -- \
  bash ../run.sh reproduced-transfer aimdo-block --budget-gib 11.9 \
  --runs 3 --stream --attribute-transfers --host-embedding \
  --head-chunk-rows 16384 --trace
```

Adding `--disable-graphs --validate-extra` checks eager fallback and changed geometry in a separate process. Remove both optimization flags for the original 12 GiB control; keep only `--host-embedding` for its ablation. `qwen_decode_control.py` adapts the supplied benchmark and `qwen_decode_control.cpp` preserves its llama generation loop. The control runner and build command are retained with the raw evidence. llama source is `c4b6890f8ae6051f1e6be32637de1319fc58fb61`, runtime source `4ea21ddbb31f8bae3c96b9d3332abe0101428b51`; binary hashes and thermal samples accompany the records. No shared environment, model file, live instance, default, release or merge changes are part of this result.
