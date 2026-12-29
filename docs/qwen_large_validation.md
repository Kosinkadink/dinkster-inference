# Dense Qwen3 large-checkpoint validation

The local input path for dense Qwen3 safetensors now has a CPU-only preflight
and an actual-forward smoke check. Qwen3-32B has not been loaded or run: no
matching checkpoint was found on this host, and no weights were downloaded.
No large-model fidelity, split execution, GPU peak or performance result is
claimed by this preparation.

## The probe reuses the actual Qwen implementation

`python -m tools.qwen_checkpoint_probe` takes a local HF directory containing
`config.json` and either `model.safetensors` or
`model.safetensors.index.json` with its named shards. It constructs the existing
`llama.Qwen3_8B` wrapper with config-supplied dimensions on the meta device.
That wrapper delegates to the same `Llama2_` forward for every supported size;
its class name describes its default dimensions. No model math is copied.

The preflight reads safetensors headers without loading tensor contents. It
requires every actual model key, including the untied generation head, checks
all shapes, rejects duplicates and inconsistent shard indexes, and reports
layer weight bytes, non-layer bytes and KV storage. It supports uniform dense
BF16, FP16 or FP32 weights. It refuses quantized, tied-head, vision, MoE,
sliding-window and scaled-RoPE variants rather than treating them as this model.
HF `lm_head.weight` maps to the existing `model.lm_head.weight`; decoder keys
stay unchanged. The optional CPU loader fills a meta model shard by shard.

The smoke fixture uses deterministic, reduced FP32 weights with three layers,
two query heads, one KV head and the real 128-wide Qwen head dimension. Its
weights are temporary and deleted when the call finishes. It exercises local
safetensors input, the actual prefill and forward, tuple KV, greedy generation
and the existing token-stream context. It compares every cached decode logit
with an uncached full-prefix forward, checks every layer's cache position, and
checks two successive generation requests and every callback prefix. Three
asymmetric prompts cover a one-token input and a changed interior token.

The retained [CPU results](qwen_large_cpu_results.json) were produced on
270K-Plus1L, Python 3.12.13, Torch 2.16.0+cu132, CK 0.2.45 and AIMDO 0.6.2,
with CUDA hidden and library CPU mode selected before model imports. The
largest cached/full-prefix absolute logit difference was 1.118e-7. Returned
tokens and all callback prefixes matched the full-prefix greedy reference on
both requests. These are reduced-fixture correctness results, not measurements
of Qwen3-32B. Regression checks also cover a valid two-shard load, a missing
head, a transposed head and an index that omits the head's actual shard.
Separate reduced BF16 and FP16 local-load checks also matched full-prefix
logits and repeated generation for the changed-interior-token prompt. The
retained smoke result confirms that CUDA was not initialized.

## Full Qwen3-32B needs a different checkpoint and more memory

The target is the dense text model `Qwen/Qwen3-32B`, not Qwen3-VL-32B or the
Qwen2.5-VL encoder used by Qwen-Image. Its published
[config](https://huggingface.co/Qwen/Qwen3-32B/raw/main/config.json) specifies
64 layers, hidden size 5120, intermediate size 25600, 64 query heads, eight KV
heads, head dimension 128, vocabulary 151936, untied embeddings and BF16.
The local input must include its complete original dense safetensors shards
and index. Later matched text comparisons also need the same local tokenizer
files and an exact retained prompt-ID array; the probe performs no tokenization.

Meta construction of this configuration through the actual model produced 707
tensors and 32,762,123,264 parameters without materializing weights:

| Storage item | Bytes | GiB |
| --- | ---: | ---: |
| All BF16 weights | 65,524,246,528 | 61.024210 |
| One transformer layer | 975,196,672 | 0.908223 |
| Embedding, head and final norm together | 3,111,659,520 | 2.897959 |
| KV, batch 1, capacity 640 | 167,772,160 | 0.156250 |
| KV, batch 1, capacity 40960 | 10,737,418,240 | 10.000000 |

For illustration only, 32 layers weigh 29.063126 GiB. Keeping both the head and
embedding with one such range would make that device's weights 31.961084 GiB,
before its KV, activations, attention workspace, staging, communication,
graphs and allocator reserve. This arithmetic is not a placement plan or a
measured peak. KV grows by 262144 bytes per token across all layers at batch 1
in BF16 and must be charged to each layer's owner.

A resident BF16 proof needs more than 61.18 GiB aggregate device capacity even
for the 512+128 case, plus the unmeasured working set. Two 48 GiB cards are a
candidate where neither card can hold all weights alone. RipperPC's two
engineering 96 GiB cards could instead test explicitly constrained per-process
budgets, but that proves a budget-constrained split, not physical single-card
incapacity. No hardware or budget was selected or claimed here. A 128 GiB host
is a practical preparation target for ordinary resident CPU loading/staging;
the actual host peak still needs measurement.

Read-only inventory checked `/home/jed/Dinkster/Models`, the Dinkster store
registry and registered lane store, `/home/jed/.local/share/dinkster`, the
conventional HF cache location, and lane checkpoint names/indexes on this host.
The found Qwen files were Qwen-Image diffusion FP8 (20,430,635,136 bytes),
Qwen2.5-VL-7B FP8 (9,384,670,680 bytes), and Qwen-Image VAE (253,806,246 bytes),
with copies/links in that worker's installation. None supplies dense Qwen3-32B.
Other machines' inventories were not inspected. This host has about 46 GiB
RAM, a 12 GiB GPU and 33 GiB free disk, so it cannot store a new 61 GiB dense
checkpoint at the checked location or serve as a resident large-model target.

## Resident ranges reuse the shared planner and actual Qwen forward

Preparation starts at inference main `65e50087914ed42fbd3d9325120263908c3180fe`.
The inspected decode branch is `python-qwen-decode-2374` at
`69442d798d4f7cf91ee6bd690f0be20685a8776c`. The integrated shared placement
branch is `block-placement-2374` at `be2696bd9412405f48e0a2329aa0b78b0b398ece`.
Its `plan_spans(sizes, devices, counts=None, shares=None, room=None)` consumes
per-layer bytes and returns contiguous ranges with an exclusive `last`.
The preflight's `layer_weight_bytes` can feed that callable unchanged;
`outside_layer_weight_bytes` and `kv_bytes_per_layer` expose additional costs.
Its `place_blocks` execution adapter recognizes H3 and Flux, not Qwen.

The isolated `place_qwen_ranges` scope runs shallow layer-range views through
the unchanged `Llama2_.forward`. Ordinary `ModelPatcher` instances load disjoint
weight groups and detach to CPU on exit. The original wrapper and state-dict
keys remain intact; callers must not use it concurrently with the scope.
The existing cache initializer remains the authority: tuple KV
uses `[batch, kv_heads, capacity, head_dim]`; available fixed KV uses
`[batch, capacity, kv_heads, head_dim]`. CPU smoke exercises the tuple path
only. Each range initializes its own cache counters and keeps layer-local KV
beside its weights. The adapter transfers hidden states at real range
boundaries and sends the last hidden state to the final norm/head owner.
It adds no allocator, planner, model math or private KV implementation.

Planning subtracts embedding/head/norm ownership, then sends weight plus live
KV bytes per layer to `plan_spans`. Explicit `room` is usable bytes after the
caller's workspace reserve; the default subtracts the shared minimum inference
memory from current free memory. An automatic plan that needs streamed weights
is refused before patchers or KV are allocated. Shared Qwen weight staging with
protected layer-local KV is still missing; resident support does not imply
large-model low-VRAM support. Full residency is checked after loading.

CPU tests cover automatic and forced asymmetric splits, reversed embedding/head
owners, an owner with zero layers, exact-fit room accounting, repeated prefill
and decode, persistent KV pointers, boundary copies, unchanged single-device
results and refusal before CUDA initialization. Logical CPU ranks all use one
physical CPU. They establish execution contracts, not multi-GPU correctness.

The next evidence gate needs an authorized complete Qwen3-8B checkpoint first,
then Qwen3-32B, and a separately authorized hardware run. It must record
real layer execution/residency, boundary transfers, per-layer KV growth,
repeated requests and streaming, matched outputs/logits, setup/first-token/
prefill/decode time and host/device peaks. It must distinguish GPU staging
from CPU-executed layers and use the same prompt IDs and footprint for
Python, Rust and llama.cpp controls. Nothing here authorizes GPU0, downloads,
cloud spend, a live-instance change, merge or release.

## The range runner produces correctness evidence, not performance claims

`tools/qwen_range_probe.py` loads only validated local dense HF safetensors.
It compares single-device and split teacher-forced logits, exact greedy tokens,
two repeated generation requests and streaming callbacks. It records per-step
KV positions/devices, actual range calls and copied bytes. Tolerances are
explicit (rtol/atol 0.02); raw maximum logit error is reported, not hidden by
token equality. It does not measure throughput, latency, host peaks or GPU peaks.
The runner validates greedy generation only; sampled generation and penalties
with different embedding/head owners are not established by this evidence.

The actual CPU command used for reversed owners was:

```bash
CUDA_VISIBLE_DEVICES='' DINKSTER_ACCELERATOR=cpu \
  python -m tools.qwen_range_probe --smoke --counts 1 2 \
  --embedding-device cpu:1 --head-device cpu:0 --output ranges.json
```

The reduced fixture returned identical logits (maximum absolute error 0),
tokens `[55, 55, 55]`, matching callbacks and KV positions 4, 5, 6 for all three
layers. This is not an 8B or 32B checkpoint result.

For the Qwen3-8B owner, after separate GPU authorization, use the complete local
BF16 checkpoint, exact prompt-ID JSON from the comparison control, and the
owner's approved visible-device mapping. Remove CPU-only accelerator overrides
for that separate run. With two approved visible GPUs:

```bash
python -m tools.qwen_range_probe --checkpoint /local/Qwen3-8B \
  --prompt-ids prompt.json --reference-device cuda:0 \
  --devices cuda:0 cuda:1 --counts 12 24 --max-weight-gib 17 \
  --outputs 8 --output qwen8b-ranges.json
```

Do not infer physical GPU permission from these process-local indices. The
single-device reference must fit on its GPU; use CPU as reference for 32B if
no approved GPU holds the complete model. The loader initially materializes
the full checkpoint on the host, so budget host memory for the full checkpoint
plus shard/loading temporaries and weights detached back to CPU after a scope.
Run count, share and automatic policies separately with the same prompt IDs.
Meta construction of the existing 36-layer Qwen3-8B defaults counts
8,190,735,360 parameters: 15.256 GiB BF16 weights and 90 MiB KV at capacity 640.
These are storage floors, not measured GPU peaks. The actual local checkpoint's
validated config and shard headers remain authoritative.
The 32B BF16 weight floor is 61.024 GiB plus 160 MiB KV at capacity 640; two
48-GiB devices are a candidate resident gate, not a measured fit. A 24+48-GiB
asymmetric pair requires careful explicit room and measured workspace peaks.
Neither 24+24 GiB nor a single 48-GiB device holds those resident weights.

## Request-scoped shard replay prototype

`place_qwen_ranges` opens or joins a memory job. It plans from
`memory_reservations.unreserved(..., unloadable=True)` and admits all owners'
weights and working shares atomically before loading any shard. Explicit `room`
values only cap that unreserved room after workspace; they cannot override a
competing claim. Working shares contain layer-local KV, one fixed-KV counter set
per nonempty body owner, and workspace. Weights exclude KV and counters, and a
tied embedding/projection matrix has one owner. CPU rank indices remain logical:
their admission shares are summed on the one physical CPU device.

`workspace=[bytes, ...]` specifies each owner's allowance for prefill/decode
activations, projection, transfers and graph-private memory. Its default and
floor are the loader's generic minimum inference memory. This is an explicit
allowance, not a measured graph budget or a promise that capture fits. Callers
must choose larger values from workload-specific measurements when needed.
`describe()["memory"]` reports the weight, KV, counter and workspace components
separately, along with the admitted working share for each logical owner.

The placement guards the shared source modules before preparing shallow shard
views, not just the fresh group patchers. Overlapping placements of the same
source, including shallow aliases, are refused before loading. Ownership covers
generation, replay teardown and every detach. A callback failure can be retried
inside the same placement, or after re-entering placement. Detached wrappers give
up their pending weight shares; a joined outer job retains its working-memory
high-water mark until that outer job ends, also on failure. This uses cooperative
library admission, not a process-external physical memory reservation.

`place_qwen_ranges(..., fixed_kv=True)` opts into the existing fixed-KV
implementation as an eager reference. Adding `replay=True` requests one reusable
decode graph per eligible resident shard per public `generate` call. Defaults remain unchanged. The wrapper
still runs the existing generation and sampling loop; the adapter adds no model
math, allocator, planner or separate greedy loop.

Each replayed shard requires resident CUDA weights, batch one, BF16 or FP16, disabled
autograd, enabled CUDA graphs and plain fixed KV after prefill. Explicit masks,
explicit positions and unsupported inputs run eagerly. Each shard captures only
its unchanged local forward. Hidden transfers, final normalization, projection
and sampling stay outside capture. CUDA boundaries without peer access use
blocking device-to-host then host-to-device copies; they never require P2P.
Capture failure restores the current shard's counters, releases all request
graphs and falls back eagerly for the remaining shards and steps;
execution errors after replay starts propagate. `placement.replay_enabled` can
disable and re-enable replay within a request without resetting KV position.
Disabling replay releases all graphs before the next shard runs; re-enabling
captures fresh shard graphs against the current KV counters.
The graph reads device-side positions and advances host indices once per replay.
Graph buffers are dropped when generation ends, including on errors, and before
placement detaches. `describe()["replay"]` counts eager/replayed shard calls
separately from setup forwards, reports captures and replays per device, and
records synchronized warmup and capture costs, failures, fallbacks and live graphs.
`tools.qwen_replay_probe` compares local-checkpoint fixed-KV eager and replay
through real `generate`, independently observes native capture exits, checks
transfers stay outside capture, and records callback timing and peak memory.
Its fault cases cover later-shard capture and replay failures and a callback exception.
Native graph weak references and allocated bytes distinguish released graph
objects and tensors from allocator reservations.

Unlike `PositionGraphSession` in the decode probe, which builds 127 positional
graphs and uses its own greedy loop, this prototype captures one step and keeps
the public generation contract. It does not replace or claim equivalence to that
probe's hardware measurements.

CPU validation compares tuple KV, fixed-KV eager and replay fallback for greedy
and sampled generation with short, changed and restored prompts and callbacks.
A disposable CPU ATen trace replay also matched BF16 fixed-KV eager output:
eight requests, 40 replayed steps, transitions through eager, and eight injected
capture failures. CUDA stayed uninitialized. This exercises actual CPU tensor
operations and controller bookkeeping, not CUDA capture or performance.
These CPU checks make no CUDA or performance claim. Large-checkpoint equivalence
remains separate from the bounded official-checkpoint CUDA checks below.

## Host-staged CUDA validation

LesserRipperPC on 2026-12-28 has an RTX 5060 8 GiB (visible CUDA 0, SM 12.0)
and RTX 3090 24 GiB (visible CUDA 1, SM 8.6), driver 595.112.07, PyTorch
2.16.0+cu132 and comfy-kitchen 0.2.45. Both cards were claimed exclusively
through `tools/gpu-claim run --count 2`. CUDA reported no peer access in either
direction, matching the NODE topology. All boundary copies used the explicit
host-staged route; capture-state checks verified they ran outside capture.

The checkpoint was official `Qwen/Qwen3-0.6B` revision
`c1899de289a04d12100db370d81485cdf75e47ca`, weight SHA256
`f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
The tied loader validates its serialized duplicate head against the embedding
and keeps one resident vocabulary weight. Each normal case used public
`generate`, fixed KV, 16 output tokens, prompt IDs `[3, 11, 5, 23]` followed by
their reversal, and two separate requests. Sampling used seed 2374.

| Case | Layer counts on 5060/3090 | Embedding/head owner | Native captures | Shard replays | Eager/replay tokens |
| --- | --- | --- | --- | --- | --- |
| Greedy | 11/17 | 5060 | 4 | 60 | Exact |
| Sampled | 11/17 | 5060 | 4 | 60 | Exact |
| Reversed owners | 17/11 | 3090 | 4 | 60 | Exact |
| Empty embedding rank | 0/28 | 5060 | 2, both on 3090 | 30 | Exact |

Every case also passed replay/eager/replay transitions, an injected capture
failure on the last shard, an injected replay exception on the last shard,
and a callback exception. Failure invalidated the request instead of repeating
already-consumed shards. Native graph objects became unreachable, live graph
counts returned to zero, and allocated bytes returned exactly to their
pre-generation values after every request, including failures. Detach moved
model weights to CPU; only the probe's 8 KiB caller-owned embedding remained
allocated on its owner. A separate non-timing observer compared every logit,
active KV key/value and position/seqlen counter across all 28 layers and 16
steps: replay, transitions and capture-failure fallback were bitwise equal to
fixed-KV eager.

For the 11/17 greedy diagnostic, synchronized median decode callbacks were
15.3 ms eager and 3.94 ms replay. The warmed eager request took 248 ms and the
second replay request took 126 ms including setup. Across the two replay
requests, eight warmup shard forwards cost 62.5 ms and four captures cost
35.8 ms. The first eager request included cold kernel setup and took 1.159 s;
it is not a warmed comparison. Peak allocated memory was 660.0/543.5 MiB on
5060/3090 in both modes. Peak reserved memory was 672/554 MiB eager and
740/590 MiB replay. Reserved allocator memory is distinct from live graph/KV
allocations. These are short, host-staged local diagnostics, not an 8B/32B,
peer-transfer or general throughput claim.

With the same checkpoint already local and both GPUs exclusively claimed:

```bash
python -m tools.qwen_replay_probe --checkpoint /local/Qwen3-0.6B \
  --prompt-ids prompt.json --devices cuda:0 cuda:1 --counts 11 17 \
  --outputs 16 --output replay.json
```

Add `--sample` for the seeded case, use `--counts 17 11 --embedding-device cuda:1`
for reversed owners, or use `--counts 0 28` for an empty embedding rank.

## Official 8B resident CUDA validation

Official `Qwen/Qwen3-8B` BF16 revision
`b968826d9c46dd6066d109eabc6255188de91218` was downloaded into the isolated
LesserRipperPC lane. All five shards matched the official LFS SHA256 values.
Header validation found 16,381,470,720 weight bytes across 36 layers. No
quantization, substituted weights, CPU-executed layers or model-math changes
were used. The public `generate` and original range-local forward remain the
execution path; eager remains the default.

The retained official-tokenizer prompt contains 283 tokens about ordered GPU
transfers. Each case generates 32 tokens with batch one and fixed KV capacity
315, then repeats with the reversed prompt IDs. The split assigns layers
0:10 and the embedding to the 5060, layers 10:36 and the untied head/final norm
to the 3090. Full resident parameter ownership is checked after ModelPatcher
loads each group. The separate single-card control assigns everything to the
3090. Exclusive claims selected the UUIDs recorded above; the control exposes
the 3090 as process-local CUDA 0. CUDA again reported no P2P either direction,
so all 64 split boundary transfers across the two normal requests explicitly
staged through CPU outside capture. The single-card control had no transfers.

| Case | Native captures / shard replays | Warm eager / replay decode median | Second eager / replay request |
| --- | ---: | ---: | ---: |
| 10/26 split, greedy | 4 / 124 | 27.238 / 25.712 ms | 0.953 / 0.980 s |
| 10/26 split, sampled, seed 2374 | 4 / 124 | 27.358 / 25.824 ms | 0.959 / 0.983 s |
| 3090 only, greedy | 2 / 62 | 22.487 / 21.264 ms | 0.799 / 0.824 s |

Eager and replay tokens matched exactly in both requests for all three cases;
the greedy single-card and split tokens also matched exactly. Native capture
exits were counted independently of adapter statistics. Each split request
captured one graph per resident shard. Transitions, injected last-shard capture
failure, replay exception and callback exception passed in all three cases.
Graphs became unreachable and allocations returned exactly to their
pre-generation values after each request. Detach returned every parameter to
CPU, leaving only the caller-owned 2,318,336-byte prompt embedding.

The split greedy first eager request took 2.968 s, including cold kernel work;
its first callback took 1.982 s. The first replay request took 0.993 s, with a
114.5 ms first callback. The second eager/replay first callbacks took
107.9/108.5 ms. Eight warmup shard forwards across both replay requests cost
106.6 ms; four captures cost 47.1 ms. Synchronized placement took 2.050 s
for eager and 2.414 s for replay. The single-card first eager/replay requests
took 1.498/0.837 s, with first callbacks 735.2/110.0 ms; second-request first
callbacks were 101.0/101.2 ms. Its four warmup forwards and two captures cost
85.6 and 44.5 ms, and placement took 2.031/2.425 s. CPU checkpoint assignment
took 21 ms split and 21 ms single-card, using safetensors mmap and warm local
files; this excludes download and is not a cold disk-read measurement.

The split reserves 12,902,400/33,546,240 KV bytes for 10/26 layers. Including
embedding/head ownership, resident weights occupy 5,103,588,352/11,277,882,368
bytes. Measured greedy peak allocated memory, including prefill, KV, decode
and graph setup, was 4.82/10.59 GiB in both modes. Peak reserved memory was
4.87/10.71 GiB eager and 4.94/10.74 GiB replay. After the replay requests the
driver reported 2.40/12.38 GiB free. The 3090-only control reserved 46,448,640
KV bytes; peak allocated was 15.33 GiB and peak reserved was 15.49/15.53 GiB
eager/replay, with 7.60 GiB free after replay. These are measured aggregate
headroom figures, not an attribution of every allocator byte to a workspace
or graph pool.

These short synchronized diagnostics show a smaller warm decode interval,
but graph setup makes the 32-token replay request slower overall. They do
not establish end-to-end acceleration, large-context behavior, 32B capacity,
P2P performance or general throughput. The 3090-only control is faster than
the host-staged asymmetric split and must not be combined with it as one
benchmark population.

The replay probe now records synchronized placement time, mmap checkpoint
assignment time, device UUIDs, total memory and free memory after requests.
Request times include callback synchronization and cleanup; decode medians
exclude the prefill and first decode callback where graph setup occurs. With
the official weights and retained prompt-ID array already local, the split
command inside the two-GPU exclusive claim is:

```bash
python -m tools.qwen_replay_probe --checkpoint /local/Qwen3-8B \
  --prompt-ids qwen8b-prompt.json --devices cuda:0 cuda:1 --counts 10 26 \
  --embedding-device cuda:0 --head-device cuda:1 --outputs 32 \
  --max-weight-gib 17 --output qwen8b-split-greedy.json
```

Add `--sample` for the seeded case. In the separate 3090-only claim, use
`--devices cuda:0 --counts 36` and omit embedding/head overrides. Both cards
were idle before claims and all claims were released after validation.

## Replay pays back on the measured longer requests

The same official 8B checkpoint and retained 283-token prompt were measured
on code head `27211fd66d74bb5af1b313d75d047d1de7a6cd93` with 128 and 512
greedy outputs. Each placement/length used one full-length eager warmup and
one full-length replay warmup, excluded from the measured rows, followed by
three matched pairs in eager/replay, replay/eager, eager/replay order. KV
capacity was 411 for 128 outputs and 795 for 512 outputs, identical within
each pair. Each request received fresh prompt embeddings because the ordinary
model forward modifies them in place. Embedding lookup occurred outside timing.

The placement stayed resident across each length's matched pairs. Replay
graphs remained request-scoped: every replay request paid fresh warmup and
capture costs and released its graphs before returning. Synchronized request
wall time includes prefill, sampling, callbacks, graph setup and request
cleanup; placement and subsequent validation are separate. All values below
are seconds except the percentage reduction, computed from paired request
times. The three time entries follow pair order, regardless of execution order.

| Placement | Outputs | Eager requests | Replay requests | Median paired time reduction |
| --- | ---: | --- | --- | ---: |
| 10/26 split | 128 | 3.5721, 3.5713, 3.5703 | 3.4497, 3.4498, 3.4496 | 3.40% |
| 10/26 split | 512 | 14.0787, 14.0961, 14.0961 | 13.3873, 13.3947, 13.3943 | 4.98% |
| 3090 only | 128 | 2.9757, 2.9770, 2.9757 | 2.8824, 2.8825, 2.8822 | 3.14% |
| 3090 only | 512 | 11.6727, 11.6754, 11.6753 | 11.1160, 11.1175, 11.1201 | 4.77% |

Median paired savings were 121.5/701.4 ms for split 128/512 and
93.5/556.7 ms for single-card 128/512. Median first-token eager/replay costs
were 107.6/107.7 ms and 107.7/107.7 ms for the split; single-card costs were
102.7/102.5 ms and 102.6/102.5 ms. Median per-request warmup plus capture
was 73.1/73.3 ms for split 128/512 and 62.6/62.1 ms for single-card 128/512.
Separate placement costs were 2.020/2.379 s split and 2.021/2.410 s single-card.

Every measured eager/replay pair matched all output tokens exactly, as did
repeated requests within each placement. Native capture exits confirmed two
captures per split replay request with 254/1022 shard replays for 128/512
outputs; single-card requests captured once with 127/511 replays. There were
no capture failures. All graphs became unreachable and live allocated bytes
returned exactly to the pre-request baseline. Detach returned all weights to
CPU, and releasing the caller's prompt embedding left zero allocated bytes
on every claimed device. At 512 outputs, replay peak allocated memory was
4.84/10.66 GiB split and 15.43 GiB single-card; minimum driver-reported free
memory after measured replay requests was 2.39/12.41 GiB split and 7.64 GiB
single-card. Exclusive claims were released without displacing another user.

The measured split remained host-staged, with P2P unavailable in both
directions and all transfers outside capture. Single-card and split greedy
sequences first differ at output token 52, despite exact eager/replay agreement
within each placement. No cross-placement token-equivalence claim is made.
Replay therefore pays back at these two measured lengths on each placement,
including setup, but this does not locate the exact crossover length or
establish general throughput. Single-card and split results remain separate.

## Eager divergence starts in heterogeneous BF16 projections

A non-timing diagnostic on code head
`72732fe6fd7ad26450f1339927390a81dce39719` replayed the same 283-token
prompt and first 51 generated tokens through public `generate`, with eager
execution and fixed KV capacity 411. Native greedy choices agreed with the
forced prefix in all three controls. The next output reproduced token 825
on the 3090 and token 6193 on the heterogeneous 10/26 split. No graphs were
captured and no timing sweep was repeated.

The same-device control cut the already resident 3090 model into shallow
0:10 and 10:36 views, sharing its existing parameters and using independent
range-local KV counters. This diagnostic-only cut avoids changing the public
planner's distinct-device contract. It was bitwise identical to the single
3090 range across all 36 layer outputs at all 52 steps, every logit vector,
and all active final KV keys/values. Both controls selected token 825.

The heterogeneous run first diverged in layer zero during prefill, before any
inter-device boundary. Its embedding and input-normalization output matched
exactly. The first Q projection differed in 334 of 1,159,168 BF16 elements,
maximum absolute difference 0.00048828125. K/V projection maximum differences
were 0.00390625/0.0009765625. The layer-zero residual output maximum difference
was 0.03125. Isolated `torch.nn.functional.linear` calls on both GPUs, with
byte-identical normalized inputs and official projection weights, reproduced
these Q/K/V differences exactly and matched each GPU's generation trace.
An isolated complete layer-zero prefill also matched each local range output
exactly. This locates the observed divergence in device/backend BF16 math,
independent of the split coordinator; it does not identify which GPU is closer
to a higher-precision reference.

All 52 actual host-staged boundary copies preserved their source bitwise and
ran outside capture. Every layer's KV index, position and sequence length
matched the expected step. At the mismatching prediction they were
index/sequence length 334 and position 333 on both ranges. All three controls
returned their parameters to CPU and left zero allocated CUDA bytes on detach.

| Prediction | Single 3090 and same-device cut | Heterogeneous split |
| --- | --- | --- |
| Output 51 | token 315: 33.0; runner-up 504: 27.0; margin 6.0 | token 315: 33.0; runner-up 504: 26.875; margin 6.125 |
| Output 52 | token 825: 33.75; runner-up 6193: 33.5; margin 0.25 | token 6193: 33.5; runner-up 825: 33.25; margin 0.25 |

The output-52 logit vectors differed by at most 0.5. Token 825 moved down by
0.5 while token 6193 stayed at 33.5, reversing the winner. These controls
explain this eager mismatch without transfer corruption, KV-position drift
or a same-device partition discrepancy. They do not promise bitwise output
equivalence between heterogeneous GPUs or validate every other split.

## CPU-only preparation commands

From this checkout with its dependencies installed:

```bash
CUDA_VISIBLE_DEVICES='' DINKSTER_ACCELERATOR=cpu \
  python -m tools.qwen_checkpoint_probe --smoke --output smoke.json
CUDA_VISIBLE_DEVICES='' DINKSTER_ACCELERATOR=cpu \
  python -m tools.qwen_checkpoint_probe --checkpoint /local/Qwen3-32B \
  --capacity 640 --batch 1 --output checkpoint.json
```

The second command only inspects headers; it does not load 32B weights. An
explicit `--cpu-forward --prompt-ids prompt.json` loads local weights and checks
three greedy outputs by default. The default `--max-cpu-weight-gib 1` refuses
large CPU loads; raising it is a deliberate local memory decision. Header
capacity/batch describe storage arithmetic; the forward check itself is batch
one with capacity derived from prompt plus output length. All failures return
nonzero; execution failures write a JSON error when the output location is
writable. Invalid command-line arguments use argparse's normal error output.

The wrapper checkout on this host lacks the documented `tools/lane-env.sh`.
The fresh lane therefore set `DINKSTER_HOME`, `XDG_DATA_HOME` and `TMPDIR` to
lane-owned directories explicitly, alongside CPU visibility and accelerator
variables. No root checkout, existing environment, checkpoint or live service
was modified. The lane's venv was installed from cached dependencies, with
build tooling added locally. No delegates were started.
