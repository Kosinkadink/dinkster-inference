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

`tools/verify_qwen_gguf_cpu.py` loads the complete checkpoint through the public
`sd.load_clip` path, including normal architecture detection, operations and
tokenizer selection. It runs a direct forward and three greedy steps through
managed `CLIP.generate`, compares the first generated token with direct-forward
argmax and rejects nonfinite logits:

```sh
CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu PYTHONPATH=. python tools/verify_qwen_gguf_cpu.py /path/to/Qwen3-8B-Q4_K_M.gguf
```

Both pinned official 8B Q4_K_M and Q5_0 files completed CPU FP32 execution with
254 packed tensors each. For `What is the capital of France?`, the GGUF's Jinja
template with enable_thinking=False and the ordinary tokenizer produced the
same 19 chat IDs as llama.cpp's tokenizer. The ordinary caller adds 493 right
pads to reach 512. Before the shared padding fix, both files generated token
83913 from the padded input instead of the unpadded/reference token 785. The
caller now selects valid embeddings using process_tokens' attention mask;
valid chat special tokens remain. Both files' padded-generation first logits
equal the unpadded direct-forward logits exactly across all 151936 entries
(zero absolute and relative tolerance), not just the selected first token.
The harness observes the existing output head with a call-local hook, removes
the hook on success or error, and changes no model or generation implementation.
The shared caller passes only embeddings, with no accompanying input IDs or
position data to select. Other callers' input-ID and position contracts are
unchanged.
A dense, non-GGUF regression also checks left padding, right padding and a
valid interior token with the same ID as padding when the mask admits it.

The independent reference is llama.cpp at
7635c1fd4ea1183536bbefe7bf1f2d5aafafdad9, compiled with GGML_CUDA=OFF, four
CPU threads and FP32 KV. `tools/gguf_reference_cpu.cpp` calls its existing model,
tokenizer and decode APIs on the exact same packed file; it defines no model.
Both implementations produced [785, 6722, 315], or `The capital of`.
Raw first logits are finite [151936] vectors but are not numerically equal:

| File | First-logit RMSE | Maximum absolute difference | Top-10 overlap |
| --- | --- | --- | --- |
| Q4_K_M | 0.171835 | 0.865196 | 9/10 |
| Q5_0 | 0.119756 | 0.500205 | 10/10 |

These measurements establish chat-ID and short greedy agreement for this
prompt, not exact logit parity. The reference's quantized CPU arithmetic differs
from the explicit FP32 dequantize-and-matmul path. The layer-zero projection
control below isolates one difference, but does not explain the full-logit
residual. Broader Unicode, multi-turn/tool templates,
unequal-length batch generation, default mixed precision and CUDA remain open.

To reproduce, build that llama.cpp revision's llama target with a CPU-only
configuration, then compile the API driver against its headers and libllama:

```sh
c++ -O2 -std=c++17 -I/path/to/llama.cpp/include -I/path/to/llama.cpp/ggml/include tools/gguf_reference_cpu.cpp -L/path/to/llama.cpp/build/bin -Wl,-rpath,/path/to/llama.cpp/build/bin -lllama -o /path/to/reference-cpu
printf '<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n' > /path/to/prompt.txt
CUDA_VISIBLE_DEVICES="" /path/to/reference-cpu /path/to/model.gguf /path/to/prompt.txt /path/to/reference-logits.f32 /path/to/reference.json
CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu PYTHONPATH=. python tools/verify_qwen_gguf_cpu.py /path/to/model.gguf --reference-prefix /path/to/reference
```

The comparison rejects mismatched chat IDs or greedy continuations and reports
raw logit errors without labeling numerical differences as a parity pass.

## Packed residency composition checks

The CPU composition combines coverage 861c6e66e23832fdeb56d32995f16a5204d6764d
with packed residency 0116671a199288fbb69f3f2045a6aeaccd677caf. Both public
GGUF loader guards remain unchanged. The full-file harness invokes the text
loader with its default `disable_dynamic=False` while a rejecting sentinel
occupies `CoreModelPatcher`. This proves that the text guard bypasses the
dynamic selection path even though CPU's default core patcher is itself
static. The existing native diffusion-loader regression applies the same
sentinel in memory, balanced and eager modes.

The harness records each original packed tensor's data pointer, storage
identity, logical shape, quantization type and SHA256 before the public
loader installs weights. It checks the complete packed set after loading,
managed generation and unpatching, including the original source tensors.
It also checks all padded-generation first logits against unpadded direct
forward with zero tolerance. These are real CPU tensors and public loader
calls, not simulated dynamic residency or accelerator evidence.

Both complete official Qwen3-8B Q4_K_M and Q5_0 files passed: 399 source
tensors, 254 original packed backings, 19 valid prompt tokens and 493 masked
pads per file. Managed generation produced [785, 6722, 315] in both cases.
The existing same-file native reference errors remain unchanged at the values
above. An unguarded lower-level text-loader negative control reached the
rejecting sentinel, confirming that the guard check distinguishes that path.
The combined GGUF, Qwen generation, dynamic-buffer restore and prefetch
regressions passed on CPU; no CUDA test ran for this composition.

For a CUDA composition, retain these source-backing and padding checks around
the existing constrained cold/warm/eviction/reload harness. CPU storage must
stay unchanged, but an intentional device copy need not share the CPU data
pointer. Compare cold, warm and post-eviction logits on the same CUDA device;
do not substitute CPU-to-CUDA bitwise equality. Keep both public guards until
the separate integration acceptance is proven. The CPU tool intentionally
rejects visible CUDA and does not enable a dynamic backend.

## CPU arithmetic attribution

Both files supply the same Qwen3 architecture metadata: 4096 hidden width,
12288 intermediate width, 36 layers, 32 query heads, 8 KV heads, 40960 context,
RMS epsilon 9.999999974752427e-7 and RoPE base 1000000. The Python compute
dtype and reference KV dtype are FP32. Embeddings match exactly. Layer-zero
RMS normalization differs by at most 5.96e-8 (Q4) or 2.98e-8 (Q5).
The full [4096,4096] layer-zero query weight decodes exactly against both
native GGML and independent NumPy, ruling out that weight's unpacking as the
source of its projection difference.

Using the identical captured reference normalization output separates input
and weight differences from arithmetic. Native GGML quantizes that input to
Q8_K for a Q4_K query weight, or Q8_0 for a Q5_0 query weight. Calling its
existing activation quantizer and dequantizer before ordinary FP32 matmul
reduces the projection error to FP32 reduction noise:

| Same-input query projection RMSE | Q4_K_M | Q5_0 |
| --- | --- | --- |
| Existing decoded-weight FP32 matmul | 2.28518e-4 | 9.33951e-5 |
| Native activation roundtrip, decoded-weight FP32 matmul | 1.08014e-8 | 8.87041e-9 |
| Native packed GGML vec-dot | 9.42304e-9 | 0 (exact) |

This attributes the first substantial query-projection divergence to CPU
activation precision, not a decoder error or padding. It does not establish
full-model numerical parity. Applying native activation roundtrips to every
packed Linear input in the existing Python model still leaves first-logit
RMSE 0.168560 (Q4) and 0.096459 (Q5), versus 0.171835 and 0.119756 without
those diagnostic hooks. Further attention/layer arithmetic attribution is
still needed; no production arithmetic was changed to chase the reference.

The diagnostic tools call existing model, quantization and native reference
APIs. They contain no second decoder or model. Use the pinned llama.cpp build
above, including its libggml-base and libggml-cpu shared libraries. Initialize
the native CPU backend before calling packed vec-dot; its FP16 lookup tables
are required even when calling kernels directly.

```sh
c++ -O2 -std=c++20 -I/path/to/llama.cpp/include -I/path/to/llama.cpp/ggml/include tools/trace_gguf_reference.cpp -L/path/to/llama.cpp/build/bin -Wl,-rpath,/path/to/llama.cpp/build/bin -lllama -lggml-base -o /path/to/trace-reference
GGUF_TRACE_PREFIX=/path/to/trace CUDA_VISIBLE_DEVICES="" /path/to/trace-reference /path/to/model.gguf /path/to/prompt.txt /path/to/trace-logits.f32 /path/to/trace-result.json
CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu PYTHONPATH=. python tools/attribute_gguf_cpu.py /path/to/model.gguf /path/to/trace /path/to/llama.cpp/build/bin
```

The prompt is the exact chat string above. Repeat for each file. The native
callback captures the first prompt evaluation only, including raw query
projection before normalization/RoPE. The Python tool writes
`/path/to/trace-attribution.json` with metadata, shapes and numerical metrics.
It requires the pinned native ABI and a CPU-only Torch environment; it is a
diagnostic harness, not a selectable inference backend.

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
   On the real Q4_K layer-zero query, packed storage is 9437184 bytes, the
   inferred dense uint8 geometry is 16777216, and decoded FP32 is 67108864.
2. `GGUFLayer._gguf_weight` transfers packed data directly, decodes and applies
   functions. It bypasses `ops.cast_bias_weight`'s VBAR/prefetch/pin lifecycle and
   `uncast_bias_weight`'s release path. The Embedding row path also transfers
   through its own `.to` call.
   A real packed query row with a raising weight_lowvram_function still runs,
   establishing that the existing low-VRAM patch hook is ignored on this path.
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
