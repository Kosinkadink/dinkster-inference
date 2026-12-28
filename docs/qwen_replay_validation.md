# Single-owner Qwen3 replay validation

Official Qwen3-0.6B BF16 generation on an RTX 4070 Ti matched fixed-KV eager
execution exactly with request-scoped reusable CUDA replay. This result covers
one resident owner only; it establishes no 8B, 32B, split-device or other-backend
correctness or performance claim.

## Exact inputs and execution

- Tested library pin: `8b8394373ee82269fc6e37623325b91e68ddeb69`.
- Checkpoint: `Qwen/Qwen3-0.6B`, revision
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- Official `model.safetensors` SHA256:
  `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
- Hardware: RTX 4070 Ti, SM 8.9, 12,282 MiB, exclusively claimed on Plus1L.
- Interpreter: Python 3.12.13, torch 2.16.0+cu132, comfy-kitchen 0.2.45,
  comfy-aimdo 0.6.2. Native CK flash decode was available and used unchanged.
- Both paths used `place_qwen_ranges` with one `cuda:0` owner, capacity 640,
  `fixed_kv=True`, BF16 weights/execution/KV, batch one, and public `generate`.
  Replay alone added `replay=True`. No alternative model loop or attention
  replacement was used. Official redundant tied-head storage was validated and
  discarded by the shared loader, without constructing an untied head.

The official file stores 1,503,264,768 tensor bytes, including a redundant
311,164,928-byte tied vocabulary copy. Resident model weights are
1,192,099,840 bytes; the redundant checkpoint copy is not a resident GPU head.

## Outputs, state and failure paths matched

Correctness requests used 16 outputs, `stop_tokens=[]`, and seed 2374. Both
greedy and ordinary sampled generation ran the same four prompts: 64 tokens,
one token, a changed final token in the 64-token prompt, and the restored
original prompt. The longer prompt repeats the official tokenizer encoding of
"Explain why the sky is blue in a few simple sentences. "; the changed final
token uses the encoding of "green", and the short prompt encodes "Hello".

All eight replay requests captured one graph and replayed 15 steps. Tokens,
every streamed callback prefix, full logits at every step, and all active K/V
tensors in every layer matched fixed-KV eager exactly. Maximum logit absolute
difference was 0.0. Host indices and device position/seqlen counters matched
consumed-token counts throughout.

A request switched from replay to eager for two steps and back to replay,
retaining one graph and replaying 13 steps. Its logits and active KV were exact.
A callback exception propagated and released the request graph. An injected
exception after real CUDA capture restored state and completed through eager
with exact logits/KV and no replay. Disabled graphs ran fixed-KV eager; a mocked
unavailable-flash dispatch returned tuple KV and ran without capture. The latter
is a fallback test, not a claim that native Ada flash was unavailable. Capacity
641 was refused against the 640 plan. Every completed request reported zero
live graphs, reset its request context, and placement detach returned all
original model parameters to CPU. No product source fix was needed in this run.

## Costs include recapture on every request

The cost input repeats the same prompt encoding to 512 tokens and generates
128 greedy outputs with `stop_tokens=[]`. The table's warm values are medians
of the last five of six requests per path in one process. Correctness hooks
were removed for these measurements. Every replay request, including warm
requests, captured one new graph and replayed 127 steps; graphs never survived
between requests. Decode time per token includes setup/recapture amortized over
127 decode outputs, sampling, callbacks and request teardown.

| Measurement | Fixed-KV eager | Reusable replay |
| --- | ---: | ---: |
| Process-cold first generation, ms | 1364.05 | 932.79 |
| Process-cold first output, ms | 394.90 | 393.89 |
| Warm complete generation, ms | 922.21 | 509.55 |
| Warm first output, ms | 13.48 | 13.80 |
| Warm amortized decode output, ms | 7.155 | 3.903 |
| Warm peak allocated, bytes | 1,284,656,640 | 1,284,656,640 |
| Warm median peak reserved, bytes | 1,306,525,696 | 1,354,760,192 |

Process-cold values came from separate fresh interpreters, with no preceding
model forward; they exclude checkpoint loading, placement and initial embedding
lookup. They are single observations, not medians. Warm paths ran eager then
replay; recorded GPU temperatures were 53-58 C, without thermal matching or
alternation. These are bounded measurements on this model and environment,
not a general speedup promise.

Separately instrumented 64-token correctness requests measured a 23.80 ms median
for the two setup warmups, capture, counter restoration and first replay
together. The capture context alone took 7.75 ms median wall time. These
instrumented diagnostics are excluded from the warm timing table. Allocated
memory after every timed request was stable at 1,193,162,752 bytes. Reserved
memory after request teardown was allocator-cached memory, not a live graph.

The exclusive claim was released after each bounded run. Final GPU usage was
15 MiB with no validation process left. No RipperPC, 32B, split-device, release
or merge action formed part of this validation.
