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

## Split execution stays with the shared owners

Preparation starts at inference main `65e50087914ed42fbd3d9325120263908c3180fe`.
The inspected decode branch is `python-qwen-decode-2374` at
`69442d798d4f7cf91ee6bd690f0be20685a8776c`; its existing probe hard-codes an 8B
control/checkpoint. The inspected shared placement branch is
`block-placement-2374` at `5ce8428e9840d595ebb5dc66dbfa762a0c3c5260`.
Its `plan_spans(sizes, devices, counts=None, shares=None, room=None)` consumes
per-layer bytes and returns contiguous ranges with an exclusive `last`.
The preflight's `layer_weight_bytes` can feed that callable unchanged;
`outside_layer_weight_bytes` and `kv_bytes_per_layer` expose additional costs.
Its `place_blocks` execution adapter currently recognizes H3 and Flux, not
Qwen. This probe does not claim that calling it on Qwen works.

The Qwen and placement owners were asked to coordinate the actual forward
adapter. The existing cache initializer must remain the authority: tuple KV
uses `[batch, kv_heads, capacity, head_dim]`; available fixed KV uses
`[batch, capacity, kv_heads, head_dim]`. CPU smoke exercises the tuple path
only. Split execution must keep each layer's KV beside its weights, transfer
activations at range boundaries and preserve request ownership. This work adds
no allocator, planner, split forward or private KV implementation.

The next evidence gate needs an authorized complete checkpoint and the shared
Qwen range adapter, then a separately authorized hardware run. It must record
real layer execution/residency, boundary transfers, per-layer KV growth,
repeated requests and streaming, matched outputs/logits, setup/first-token/
prefill/decode time and host/device peaks. It must distinguish GPU staging
from CPU-executed layers and use the same prompt IDs and footprint for
Python, Rust and llama.cpp controls. Nothing here authorizes GPU0, downloads,
cloud spend, a live-instance change, merge or release.

## Commands remain local and CPU-only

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
