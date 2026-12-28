# Released MAGI-2 packed checkpoints

This independently authored converter operates on user-supplied local
safetensors files. It makes no network requests and executes no checkpoint
code. The MAGI Model Community License applies to source weights and their
quantized derivatives. This tool grants no model rights, commercial permission,
or permission to redistribute converted weights. No model code or weights are
included in this repository.

## Convert locally on CPU

Install the library and run `python -m tools.quantize_magi2 INDEX OUTPUT` from
the checkout, or call `dinkster_inference.magi2_packed.convert_checkpoint`.
INDEX is the local `model.safetensors.index.json`; shard paths are resolved
relative to it and cannot leave its directory. Use a dedicated OUTPUT directory.
The default encoding is `int8-row`; `--encoding nvfp4` selects NVFP4.

Only `block.layers.L.mlp.moe_mlp.W_gate_up` and `W_down` are quantized.
These logical names have no `.weight` suffix. All other tensors retain their
exact bytes and dtype, including FP32 `router.weight`, `router.expert_bias`,
adapters and mHC projections. Source header keys must match the complete local
index. The released source pin is `sand-ai/MAGI-2` revision
`43a3c128df8df62625dde2742306ce401c3cef34`; the revision field records the
caller's provenance claim, not a network verification. Index, header and
per-part payload SHA256 values identify the actual local inputs.

`--experts-per-part` defaults to 64. `--max-part-mib` defaults to 256 and caps
each safetensors file including its header. `--max-working-mib` defaults to 256
and limits quantization subtiles inside each file, independently of file size.
The working limit uses a conservative 64 bytes per source element estimate;
it is not a process RSS limit. Python, Torch, allocator retention and manifest
metadata consume additional memory. Raw copies use at most 8 MiB read buffers.
The converter refuses a budget too small for one expert or one raw leading-axis
slice. It never transposes or expands a whole bank.

## Reuse the released indexed reader

Import `IndexedCheckpoint` and `PackedCheckpoint` from
`dinkster_inference.magi2_packed`. Use `IndexedCheckpoint(local_index_path)`
for the original `model.safetensors.index.json`, or
`PackedCheckpoint(local_manifest_path)` for `magi2-packed-v1`. Neither makes
network requests. The original index has a `weight_map`; packed manifests have
`format: magi2-packed-v1`. Both readers expose the same bounded read methods,
`logical_shapes`, and `manifest["tensors"]` metadata.

`is_packed_checkpoint(path)` identifies the packed format family in local JSON
metadata, including renamed `.json` manifests. It returns false for non-JSON
paths without opening them, and for an original indexed checkpoint. It does not
validate a checkpoint. Malformed JSON and I/O errors propagate; unknown packed
versions return true so `PackedCheckpoint` rejects them explicitly rather than
falling back to a dense loader.

Both readers expose `.tensors`, the same validated metadata mapping as
`manifest["tensors"]`. Treat it as read-only. It includes routed banks as well
as dense tensors; `encoding == "raw"` alone cannot identify dense tensors in an
original index. Dense-only model configuration must exclude the two routed
bank key suffixes listed above. `iter_raw_parts(key)` also refuses those banks.
Construct the reader and validate the model-specific inventory before model
allocation, then retain the reader as the per-call expert source through the
patcher's model options. The reader does not own patcher or model lifetime.

`IndexedCheckpoint` shares the converter's validation of local paths, complete
index/header key agreement, dtype/shape, contiguous offsets and source lengths.
Construction reads metadata only, before any tensors. The caller must still
check the complete released model signature/inventory before allocating the
model; an internally valid partial index is not a complete model. The original
index supplies no payload checksums, so source payloads are not authenticated.
Index and header SHA256 values record provenance without bulk source reads.

For the indexed reader, `manifest["format"]` is `safetensors-index` and all
tensor encodings are `raw`. This describes the in-memory adapter, not a new
on-disk index. Its `max_read_bytes` argument defaults to 256 MiB and bounds
each leading-axis raw slice, independently of source file size. Physical source
tensors use global offsets, while packed-part tensors use local offsets; the
shared reader resolves both without exposing that distinction to consumers.

Dense loading uses only non-routed keys with `iter_raw_parts`, retaining exact
source dtypes, including FP32 router weights and biases. This method refuses
routed banks even in an original index, preventing accidental full-bank dense
loading. Expert reads use the same head-local bounded APIs below. Their raw
components contain only `weight`; `dequantize_experts(components, "raw", dtype)`
casts just that requested tile on its current device. Residency, interruption
and stream-fencing ownership remain with the provider.

## Manifest and layouts

`magi2-packed.json` is published atomically after all files finish. Its
`format` is `magi2-packed-v1`, `quantizer` is `magi2-rne-v1`, and `layout` is
`row-major-low-nibble-first`. `source` records revision, index SHA256,
per-source-file header SHA256 and length, and the complete tensor inventory.
`tensors` maps each original source key to:

- `shape`: the original logical dimensions.
- `dtype`: the original safetensors dtype, including for quantized banks.
- `encoding`: `raw`, `int8-row`, or `nvfp4`.
- `parts`: ordered, complete, nonoverlapping leading-axis ranges. Each entry has
  `file`, `start` (inclusive), `end` (exclusive), `keys`, `sha256` (whole output
  file), and `source_sha256` (original bytes in this range).

`keys` maps logical components to their safetensors keys in that part file.
With e experts, N output rows and K input columns:

| Encoding | Component | Stored dtype and shape |
| --- | --- | --- |
| INT8 | weight | I8 [e,N,K] |
| INT8 | weight_scale | F32 [e,N,1] |
| NVFP4 | weight | U8 [e,N,K/2] |
| NVFP4 | weight_scale | F8_E4M3 [e,N,K/16] |
| NVFP4 | weight_scale_2 | F32 [e,1,1] |
| Raw | weight | Original dtype and leading-axis slice shape |

INT8 uses max-absolute/127 per output row, signed codes -127 through 127,
round-to-nearest-even, and scale 1 for an all-zero row. NVFP4 uses E2M1 codes
for magnitudes [0,0.5,1,1.5,2,3,4,6], bit 3 for sign, first column in the low
nibble. K must be divisible by 16. Each expert's entire matrix uses one FP32
outer scale max-absolute/(448*6), or 1 for an all-zero matrix. Each block of
16 consecutive input columns has E4M3FN scale max-absolute/(6*outer), rounded
to E4M3FN. Zero-rounded block scales decode as zero. Codes use nearest-even
rounding after division by the two stored scales. No clipping calibration,
rotation, activation quantization, or physical GPU swizzle is applied.

NVFP4 dequantization computes signed E2M1 * block scale * outer scale in
FP32, then rounds once to the requested compute dtype (BF16 by default).
Neither scale multiplication rounds through BF16 first.

The release's fused gate/up matrix remains [4096,4096,512], with gate rows
before up rows inside each expert. Down remains [4096,512,2048]. Expert IDs
remain global head-major IDs: head = ID // 256. The outer scale spans both
gate and up halves; splitting them changes the quantizer.

## Read bounded tiles and resume

`PackedCheckpoint(path)` defaults to `verification="full"`: it validates the
version, complete source inventory, relative paths, ranges, checksum syntax,
every component's header/dtype/shape and file size, then all file checksums.
Use this for conversion checks and explicit integrity checks.

Ordinary inference uses `PackedCheckpoint(path, verification="on_read")`.
Construction reads only the manifest and part headers, not part payloads.
The first access to each part streams its whole file through SHA256 before
any tensor is yielded, including through `iter_expert_parts`. Later accesses
reuse that verification within this reader only, provided the manifest and
accessed part still have the same device, inode, size, mtime and ctime.
Identities are checked before verification and before and after tensor copies.
A replacement or detected change raises an error requiring the checkpoint to
be reopened; a new reader verifies its contents before use. Untouched parts
are verified when first used. No verified state persists across reader opens.

`validate_unchanged()` checks the manifest and every part's identity without
reading payloads. `verify_all()` explicitly rescans all part contents, even
previously verified parts. Verification uses bounded buffers and retains no
tensors. These checks detect local corruption and ordinary file replacement;
they do not authenticate an untrusted manifest or defend against a hostile
filesystem that forges file identities. Obtain manifests and expected digests
through a trusted channel, and do not mutate files while using the reader.

`logical_shapes` exposes original key-to-shape tuples for packed detection;
physical NVFP4 dimensions never replace the logical source dimensions.
Raw-encoded routed banks are rejected at construction, before dense loading.

`read_experts(key, start, stop, dtype=torch.bfloat16)` returns CPU [stop-start,N,K].
`read_expert(key, expert_id, dtype=torch.bfloat16)` returns one CPU [N,K].
The end (`stop`, or `expert_end` in a provider) is exclusive: [15,17) contains
experts 15 and 16, even when a physical part ends at 16.
Both read only requested codes and scales, then decode them. Requests use
absolute layers 2 through 37 and flattened global IDs `head*256+local`, with
1 through 16 consecutive experts entirely within one head. There is no
16-expert alignment requirement. Physical parts may split a requested range;
the reader preserves every row and scale, including inactive rows between
active experts, in global expert order.

For a residency provider, `iter_expert_parts(key, start, stop)` yields
`(global_start, global_stop, components)` for each intersected physical part.
`components` contains CPU clones of just that intersection's packed weight and
all scale levels. File mappings close before yielding. The consumer owns each
yielded tile and should release it before advancing the iterator. Closing the
iterator early releases its references; no decoded or packed cache is retained.

An `ExpertSource.acquire(layer, start, stop, device=..., dtype=...)` provider
uses these ranges independently for the fused gate/up and down keys, whose
physical boundaries need not match. It yields the paired compute tensors
[count,4096,512] and [count,512,2048] inside its lease. The provider owns
interruption checks between reads/transfers, transfer and dequantization
budgets, one-live-lease enforcement, and stream fencing on normal and
exceptional exits. The reader itself is metadata-only and does not implement
device residency or stream fencing.

`iter_raw_parts(key)` yields `(start, end, tensor)` without assembling a full
preserved tensor. Callers own device placement, tensor lifetimes and bounded
GPU residency. The format can feed single-GPU weight-only execution without
bank expansion, but this converter makes no end-to-end runtime or quality claim.
These row-major scales must not be labeled as a TensorCoreNVFP4Layout swizzle.

Rerun the same command to resume. `.conversion.json` binds the source headers,
index and settings to each completed part. The converter rehashes source bytes
and existing parts, keeps verified files unchanged, repairs corrupt output
parts, and rejects changed input bytes or settings. Temporary parts never enter
the final manifest. Concurrent writers are refused by `.conversion.lock`.
After a hard process kill, confirm that its recorded PID is no longer running
before removing that lock and rerunning. Do not modify source or output files
while a converter or reader is using them.
