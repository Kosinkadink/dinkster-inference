# Released MAGI-2 packed checkpoints

This independently authored converter operates on user-supplied local
safetensors files. It makes no network requests and executes no checkpoint
code. The MAGI Model Community License applies to source weights and their
quantized derivatives. This tool grants no model rights, commercial permission,
or permission to redistribute converted weights. No upstream code or weights are
included in this repository.

## Load a complete local index

The ordinary `dinkster_inference.sd.load_diffusion_model` entry point accepts
the released `model.safetensors.index.json` or a converted `magi2-packed.json`.
It validates the complete released tensor inventory and logical shapes before
mapping dense weights. Schema validation uses `torch.nn` on meta so AIMDO's
unbound execution weights cannot hide required keys. Family detection sees
the original logical bank shapes. Execution uses Dinkster operations on a
separate meta model, then assigns source tensors,
preserving FP32 adapters, routers and mHC alongside BF16 compute projections.
The 72 routed banks never enter the model's dense state dict.

`dinkster_inference.magi2_index.IndexedCheckpoint(path)` exposes the BF16
index as a metadata-only logical view in `reader.manifest["tensors"]`.
Descriptors contain `shape`, safetensors `dtype`, `encoding: "raw"`, and the
local relative `file`. `iter_raw_parts(key)` maps a requested dense tensor
lazily without casting or copying it; this method rejects routed banks.
`read_expert(key, expert_id, dtype=torch.bfloat16)` copies one CPU matrix using
a bounded leading-axis slice. Its expert IDs and output orientation match the
packed reader below. Readers retain no tensors or open mappings.

Index construction checks unique JSON keys, local paths, every shard header,
exact index/header key sets, tensor offsets, dtypes, file sizes and the optional
index payload total. `validate_unchanged()` checks the index and every shard's
file identity, size and modification/change timestamps before and after reads.
Replacing any shard invalidates subsequent reads, even if its size and
modification time match. Header and index SHA256 values identify the local
metadata. The released index contains no payload digests, so these checks do
not authenticate provenance or detect same-shaped mixed revisions supplied
before loading. Obtain the full checkpoint through a trusted channel and keep
its files unchanged while the model is in use.

The patcher retains the metadata reader as `attachments["magi2_checkpoint"]`.
A caller supplies `transformer_options["magi2_source"]` for each packed forward;
the residency provider owns bounded expert leases and their cleanup. The
wrapper consumes packed text, coordinates, modality IDs and time features and
returns velocity directly. It does not implement generic single-sigma sampling.

## Convert locally on CPU

Install the library and run `python -m tools.quantize_magi2 INDEX OUTPUT` from
the checkout, or call `dinkster_inference.magi2_packed.convert_checkpoint`.
INDEX is the local `model.safetensors.index.json`; shard paths are resolved
relative to it and cannot leave its directory. Use a dedicated OUTPUT directory.
The default encoding is `int8-row`; `--encoding nvfp4` selects NVFP4.

Only `block.layers.L.mlp.moe_mlp.W_gate_up` and `W_down` are quantized.
All other tensors retain their exact bytes and dtype, including FP32 adapters,
routers and mHC projections. Source header keys must match the complete local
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

The release's fused gate/up matrix remains [4096,4096,512], with gate rows
before up rows inside each expert. Down remains [4096,512,2048]. Expert IDs
remain global head-major IDs: head = ID // 256. The outer scale spans both
gate and up halves; splitting them changes the quantizer.

## Read bounded tiles and resume

`PackedCheckpoint(path)` validates the version, complete source inventory,
relative paths, ranges, every component's header/dtype/shape, and all file
checksums before allocating tensors. Verification reads all packed bytes but
retains metadata only. It does not authenticate a manifest from an untrusted
publisher; obtain manifests and expected digests through a trusted channel.

`read_expert(key, expert_id, dtype=torch.bfloat16)` returns one CPU [N,K]
matrix. It reads just that expert's codes and scales and then dequantizes it.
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
