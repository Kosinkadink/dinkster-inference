# GGUF CPU coverage

Packed Q2_K, Q3_K, IQ4_XS and Q5_0 decode through the existing loader and
operations. Qwen3 GGUF names map to the ordinary model names. The complete
official Qwen3-8B Q4_K_M and Q5_0 files also run through the public text loader
and managed CPU generation. This is not dynamic residency or accelerator
evidence, and native-reference logits are not identical.

## Reproduce sampled verification

From the repository root, with the library dependencies installed:

```sh
CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu PYTHONPATH=. python tools/verify_gguf_cpu.py /path/to/checkpoint.gguf
python -m pytest -q tests-unit/gguf_test.py
```

The tool memory-maps each file, inventories every constituent tensor type and
samples the first, middle and last packed block of every supported quantized
tensor. It compares FP32 dequantization and FP32/FP16/BF16 output conversion
against the independent NumPy decoder in llama.cpp's `gguf` Python package.
It also exercises repeated, out-of-order embedding indices, Linear, and packed
byte preservation. Unsupported types appear by tensor name in JSON and cause
exit status 1. Nonfinite values and numerical mismatches fail the run.

The tool requests FP32 dequantization explicitly. The library's default Q8_0
policy instead computes scales in the requested output dtype. BF16 output can
therefore differ from FP32 decoding followed by BF16 conversion. This is a
precision-policy difference, not evidence of bad block ordering.

The mixed-file regression uses independent GGML block sizes and NumPy reference
decodes for Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K and IQ4_XS, alongside F32. It checks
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

## Source comparison and missing coverage

The T5 tensor names in [our GGUF loader](../dinkster_inference/gguf.py) match
the `T5_SD_MAP` table in [city96's ComfyUI-GGUF loader](https://github.com/city96/ComfyUI-GGUF/blob/6ea2651e7df66d7585f6ffee804b20e92fb38b8a/loader.py#L166-L200).
Our Qwen3 decoder shares most of its mappings with `LLAMA_SD_MAP`, but matches
`attn_q_norm` and `attn_k_norm` without requiring a trailing dot.

The Python implementation at base 65e50087914ed42fbd3d9325120263908c3180fe
supports packed Q4_0, Q8_0, Q4_K, Q5_K and Q6_K. The text architecture allowlist
is t5/t5encoder. Qwen tensor names, tokenizer metadata, generation integration
and split-file discovery are not established by this verification. This change
adds Q2_K, Q3_K and IQ4_XS using the same block/row decoder dispatch. Mixed
quantization stays packed until an operation requests decoded values.

[ComfyUI-GGUF dequant.py](https://github.com/city96/ComfyUI-GGUF/blob/6ea2651e7df66d7585f6ffee804b20e92fb38b8a/dequant.py)
also has Torch decoders for Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, IQ4_NL and IQ4_XS,
with a NumPy fallback for other types. The Python reader here rejects unsupported
types instead of silently falling back. Q4_1, Q5_0, Q5_1 and IQ4_NL remain gaps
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
unit. Full Flux/UMT5 outputs, remaining IQ types, broader tokenizer/logit checks
and real hardware residency measurements remain required.

## Qwen3 and Q5_0 follow-up

This follow-up is based on integration head
42f30d87c06bcde2ff9a04e9b32354249a2e7856. It adds Q5_0 and the Qwen3 name
mapping without importing packed residency or repeating the integrated
Q2_K/Q3_K/IQ4_XS decoders and shared prompt-padding fix. Both public GGUF
dynamic guards remain enabled.

Retained official fixtures come from
[Qwen/Qwen3-8B-GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF/tree/7c41481f57cb95916b40956ab2f0b139b296d974).
No new files were downloaded for this follow-up.

| File | Bytes | SHA256 | Packed tensors |
| --- | --- | --- | --- |
| Qwen3-8B-Q4_K_M.gguf | 5027783488 | d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785 | 217 Q4_K, 37 Q6_K |
| Qwen3-8B-Q5_0.gguf | 5720761152 | c034cdfb0ad5b3edc5cf4ac07bff3b1b214aa541e633b37191c19c3a7b119727 | 253 Q5_0, 1 Q6_K |

`tools/verify_qwen_gguf_cpu.py` runs `sd.load_clip` with normal architecture
detection and tokenizer selection, then `CLIP.generate`. It records original
packed data pointers, storage identities, shapes, types and SHA256 before
installation and checks them after loading, generation and unpatching. A
rejecting `CoreModelPatcher` sentinel verifies that the public GGUF guard
remains effective even on CPU, where the core default is itself static.

Each complete file has 399 source tensors, including 254 packed tensors.
For `What is the capital of France?`, the bundled Klein tokenizer produces
19 valid chat IDs and 493 right pads. The first generation logits match the
unpadded direct forward exactly over all 151936 vocabulary entries. Both
files generate [785, 6722, 315], or `The capital of`, matching retained
same-file llama.cpp CPU reference outputs at
7635c1fd4ea1183536bbefe7bf1f2d5aafafdad9 (FP32 KV, four threads).
Native first-logit RMSE remains 0.171834573 for Q4_K_M and 0.119756371 for
Q5_0; this is short greedy agreement, not numerical parity.

The official vocabulary's 151669 non-padding IDs and 151387 merges match the
bundled tokenizer, so these files need no tokenizer replacement. This does
not establish arbitrary GGUF vocabulary compatibility or all chat templates.
The public-load/generate regression uses a small packed Q5_0 checkpoint with
the real Qwen3-8B detection width, the existing model's reduced configuration
and the bundled tokenizer. It exercises format mapping, model selection and
managed generation without committing a model fixture.

```sh
CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu PYTHONPATH=. python tools/verify_qwen_gguf_cpu.py /path/to/Qwen3-8B-Q5_0.gguf
CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu PYTHONPATH=. python tools/verify_gguf_cpu.py --load-as text /path/to/Qwen3-8B-Q5_0.gguf
python -m pytest -q tests-unit/gguf_test.py tests-unit/qwen_generation_padding_test.py
```

Pass `--reference-prefix` to the full-file tool to compare retained `.json`
prompt/generated IDs and `-logits.f32` native outputs. The tool reports
numerical differences without treating them as parity. All checks here use
CPU tensors; accelerator, eviction/reload and placement acceptance are separate.
