# GGUF CPU coverage

Packed Q2_K, Q3_K, IQ4_XS and Q5_0 decode through the existing loader and
operations. Qwen3 GGUF tensor names map to the ordinary decoder/Hugging Face
state-dict names without expanding packed weights. Real checkpoint samples
match an independent reference. This is not full-model inference, tokenizer
equivalence, dynamic residency support or accelerator evidence.

## Reproduce sampled verification

From the repository root, with the library dependencies installed:

```sh
CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu PYTHONPATH=. python tools/verify_gguf_cpu.py /path/to/checkpoint.gguf
CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu PYTHONPATH=. python tools/verify_gguf_cpu.py --load-as text /path/to/Qwen3-8B-Q5_0.gguf
python -m pytest -q tests-unit/gguf_test.py
```

The tool memory-maps each file, inventories every constituent tensor type and
samples the first, middle and last packed block of every supported quantized
tensor. It compares FP32 dequantization and FP32/FP16/BF16 output conversion
against the independent NumPy decoder in llama.cpp's `gguf` Python package.
It also exercises repeated, out-of-order embedding indices, Linear, and packed
byte preservation. Unsupported types appear by tensor name in JSON and cause
exit status 1. Nonfinite values and numerical mismatches fail the run.
`--load-as text` or `--load-as diffusion` additionally runs the ordinary public
state-dict loader and reports mapped-key identity, packed types and metadata.

The tool requests FP32 dequantization explicitly. The library's default Q8_0
policy instead computes scales in the requested output dtype. BF16 output can
therefore differ from FP32 decoding followed by BF16 conversion. This is a
precision-policy difference, not evidence of bad block ordering.

The mixed-file regression uses independent GGML block sizes and NumPy reference
decodes for Q4_0, Q5_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K and IQ4_XS, alongside F32. It checks
the public loader and packed Linear/Embedding operations without expanding
the loaded checkpoint in place.

## Local file inventory

Measured on CPU with torch 2.16.0+cpu and gguf 0.19.0:

| File | Architecture | Constituent types | Sampled packed blocks |
| --- | --- | --- | --- |
| flux1-dev-Q8_0.gguf | flux | 304 Q8_0, 476 F16 | 912 |
| umt5-xxl-encoder-Q8_0.gguf | t5encoder | 169 Q8_0, 73 F32 | 507 |
| sdxl_base_1.0_Q8_0.gguf | sdxl | 766 Q8_0, 912 F16, 2 F32 | 2298 |
| Qwen3-8B-Q4_K_M.gguf | qwen3 | 217 Q4_K, 37 Q6_K, 145 F32 | 762 |
| Qwen3-0.6B-Q3_K_M.gguf | qwen3 | 112 Q3_K, 81 Q4_K, 3 Q5_K, 1 Q6_K, 113 F32 | 591 |
| Qwen3-0.6B-IQ4_XS.gguf | qwen3 | 196 IQ4_XS, 1 Q6_K, 113 F32 | 591 |
| Qwen3-0.6B-UD-Q2_K_XL.gguf | qwen3 | See mixed inventory below | 456 supported only |

All 6117 supported sampled blocks matched exactly under the explicit precision policy.
The tool inventories ordinary F16/F32/BF16 tensors but does not test their
loading or model-level mapping. The real-file samples are deliberately small;
they do not prove every block in a file is valid.

The Qwen files were copied read-only from RipperPC's existing
`models_T01a2779a/unsloth` inventory into the isolated CPU lane. No model download
or GPU execution was needed. UD-Q2_K_XL mixes 72 Q2_K, 69 Q3_K, 5 Q4_K,
5 IQ4_XS, 1 Q6_K, 10 IQ3_XXS, 15 IQ3_S, 10 IQ2_XS, 10 IQ2_S and 113 F32.
The last four IQ types are still unsupported: the harness reports all 45 affected
tensors and exits 1. A successful Q2_K decoder is not support for this whole file.

## Official Qwen mixed files load without a separate runtime

Pinned source: [Qwen/Qwen3-8B-GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF/tree/7c41481f57cb95916b40956ab2f0b139b296d974).
Both files' headers were inspected with HTTP byte ranges before downloading.
Each header is 5956416 bytes; an 8 MiB range contains the complete tensor table.
The full files were checked against the repository's LFS SHA256 identifiers:

| File | Bytes | SHA256 | Packed tensors |
| --- | --- | --- | --- |
| Qwen3-8B-Q4_K_M.gguf | 5027783488 | d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785 | 217 Q4_K, 37 Q6_K |
| Qwen3-8B-Q5_0.gguf | 5720761152 | c034cdfb0ad5b3edc5cf4ac07bff3b1b214aa541e633b37191c19c3a7b119727 | 253 Q5_0, 1 Q6_K |

Both files contain 145 ordinary F32 tensors and load all 399 tensors through
`load_gguf_state_dict(text_model=True)`. Q4_K_M is byte-identical to the existing
local file. Q5_0 is the missing packed type established by this inventory.
Each file's 762 sampled blocks match exactly, including FP16/BF16 output casts.

Every mapped tensor name and logical shape matches the existing Qwen3_8B model
constructed on the meta device, after the same `lm_head.weight` to
`model.lm_head.weight` adaptation used by its safetensors caller. The 36-layer
configuration comes from GGUF scalar metadata, including unsigned counts.
This is a shape-contract check, not model execution. Actual selected embedding,
query-projection and output-head rows also match independent decoding through
the same GGUFOps Linear and Embedding used for diffusion and T5.

The family boundary selects a name table and retains architecture metadata.
Qwen3 needs no rotary weight permutation. No GGUF-specific Qwen forward, kernel,
allocator or user node is added. The reader returns standard decoder names so
existing callers own their ordinary module-key adaptation.

All 151669 bundled
Qwen token IDs and all 151387 merges match the official GGUF vocabulary; its
remaining entries are padding. This inventory does not prove pre-tokenization
or chat-template parity. Split-file discovery, logit parity, CUDA behavior and
shared dynamic residency remain unverified.

## Complete Qwen CPU smoke

`tools/verify_qwen_gguf_cpu.py` loads the complete checkpoint strictly into the
existing Qwen3 model with GGUFOps, runs the bundled Qwen tokenizer, a direct
forward and two greedy generation steps. It compares the first generated token
with direct-forward argmax and rejects nonfinite logits:

```sh
CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu PYTHONPATH=. python tools/verify_qwen_gguf_cpu.py /path/to/Qwen3-8B-Q4_K_M.gguf
```

Both pinned official 8B Q4_K_M and Q5_0 files completed this CPU FP32 path with
254 packed tensors each. The prompt `The capital of France is` round-tripped
through the existing tokenizer as IDs [785, 6722, 315, 9625, 374]. Both produced
finite [1, 1, 151936] logits and greedy IDs [12095, 13], decoded as ` Paris.`.
The direct forward and generation agreed on the first token. The smoke uses
explicit FP32 decode and compute, not the default mixed-precision policy.
This is complete-file execution evidence, not independent reference-logit,
quality, tokenizer/chat-template parity, speed or accelerator acceptance.

## Source comparison and missing coverage

The Python implementation at base 65e50087914ed42fbd3d9325120263908c3180fe
supports packed Q4_0, Q8_0, Q4_K, Q5_K and Q6_K. The reader now additionally
supports Q2_K, Q3_K, IQ4_XS and Q5_0 through the same block/row dispatch. Text
mapping admits t5/t5encoder and qwen3. Mixed quantization stays packed until
an operation requests decoded values.

[ComfyUI-GGUF dequant.py](https://github.com/city96/ComfyUI-GGUF/blob/6ea2651e7df66d7585f6ffee804b20e92fb38b8a/dequant.py)
also has Torch decoders for Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, IQ4_NL and IQ4_XS,
with a NumPy fallback for other types. The Python reader here rejects unsupported
types instead of silently falling back. Q4_1, Q5_1 and IQ4_NL remain gaps
without representative files in this inventory. The four observed IQ2/IQ3 gaps
above have a representative file but are outside this first decoder increment.

[The Rust reader](https://github.com/Kosinkadink/dinkster-runtime/blob/01f806f7f3be113fbf766cc1c2cf5f2393ff4905/crates/dinkster-safetensors/src/gguf.rs)
additionally lists IQ1_S/M, IQ2_XXS/XS/S and IQ3_XXS/S. Its CPU kernels include
packed row-dot paths, unlike GGUFOps, which expands operation weights and calls
ordinary floating-point PyTorch operations. Source support is not a performance
comparison. No Rust code was executed for this unit.

## Dynamic integration must precede removing static overrides

Both `sd.load_clip` and `sd.load_diffusion_model` install GGUFOps and force
`disable_dynamic=True`. Removing only those assignments is unsafe:

1. `ModelPatcherDynamic.load.setup_param` recognizes QuantizedTensor but not
   GGUFWeightTensor. It constructs dense logical TensorGeometry rather than
   distinguishing packed backing from decoded compute bytes.
2. `GGUFLayer._gguf_weight` transfers packed data directly, decodes and applies
   functions. It bypasses `ops.cast_bias_weight`'s VBAR/prefetch/pin lifecycle and
   `uncast_bias_weight`'s release path. The Embedding row path also transfers
   through its own `.to` call.
3. Shared geometry and transfer handling must preserve GGML type and logical
   shape while accounting packed transfer, bounded decoded temporary storage
   and patched output separately. LowVramPatch preparation must run on decoded
   values and release through the same operation lifetime, including failure.
4. Remove `GGUFBalancedResidency` and its separate decoded-weight budget only
   after the shared policy handles those lifetimes. Then remove both loader
   overrides and verify CPU, CUDA, patches, pressure, eviction and reload.

No shared memory, placement, allocator or model-forward code changes in this
unit. Full Flux/UMT5 outputs, broader Qwen generation, remaining IQ types,
tokenizer/logit checks and real hardware residency measurements remain required.
