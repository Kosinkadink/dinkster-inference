"""Attribute same-file CPU differences using existing models and native GGML APIs."""
import ctypes as c
import json
import sys
from pathlib import Path

import gguf
import numpy as np
import torch
from dinkster_inference.cli_args import args
args.cpu = True
from dinkster_inference.gguf import GGUFWeightTensor, decode_gguf_tensor, load_gguf_state_dict
from dinkster_inference.gguf_ops import GGUFOps
from dinkster_inference.text_encoders.llama import Qwen3_8B

checkpoint, prefix, library = sys.argv[1:]
assert torch.cuda.device_count() == 0 and not torch.cuda.is_available(), "CPU-only environment required"
torch.set_num_threads(4)
torch.set_grad_enabled(False)
base = c.CDLL(str(Path(library) / "libggml-base.so"), mode=c.RTLD_GLOBAL)
cpu = c.CDLL(str(Path(library) / "libggml-cpu.so"), mode=c.RTLD_GLOBAL)
cpu.ggml_cpu_init.argtypes = []
cpu.ggml_cpu_init.restype = None
cpu.ggml_cpu_init()

class Traits(c.Structure):
    _fields_ = [("name", c.c_char_p), ("block", c.c_int64), ("interleave", c.c_int64),
                ("size", c.c_size_t), ("quantized", c.c_bool), ("to_float", c.c_void_p),
                ("from_float", c.c_void_p)]

class CpuTraits(c.Structure):
    _fields_ = [("from_float", c.c_void_p), ("vec_dot", c.c_void_p),
                ("vec_type", c.c_int), ("nrows", c.c_int64)]

base.ggml_get_type_traits.argtypes = [c.c_int]
base.ggml_get_type_traits.restype = c.POINTER(Traits)
cpu.ggml_get_type_traits_cpu.argtypes = [c.c_int]
cpu.ggml_get_type_traits_cpu.restype = c.POINTER(CpuTraits)
ToFloat = c.CFUNCTYPE(None, c.c_void_p, c.c_void_p, c.c_int64)
FromFloat = c.CFUNCTYPE(None, c.c_void_p, c.c_void_p, c.c_int64)
Dot = c.CFUNCTYPE(None, c.c_int, c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t,
                 c.c_void_p, c.c_size_t, c.c_int)

def metric(left, right):
    left, right = np.asarray(left, np.float32), np.asarray(right, np.float32)
    assert left.shape == right.shape, (left.shape, right.shape)
    delta = left - right
    return {"shape": list(left.shape), "max_abs": float(np.abs(delta).max()),
            "rmse": float(np.sqrt(np.mean(delta * delta))), "exact": bool(np.array_equal(left, right))}

def reference(name):
    meta = json.loads(Path(prefix + "-" + name + ".json").read_text())
    assert meta["type"] == 0, meta
    raw = Path(prefix + "-" + name + ".bin").read_bytes()
    return np.ndarray(tuple(meta["ne"])[::-1], dtype=np.float32,
                      strides=tuple(meta["nb"])[::-1], buffer=raw).squeeze().copy()

def roundtrip(values, weight_type):
    values = np.ascontiguousarray(values, dtype=np.float32)
    width = values.shape[-1]
    flat = values.reshape(-1, width)
    wt = cpu.ggml_get_type_traits_cpu(int(weight_type)).contents
    qt = base.ggml_get_type_traits(wt.vec_type).contents
    qcpu = cpu.ggml_get_type_traits_cpu(wt.vec_type).contents
    decode = qt.to_float
    if qt.name == b"q8_K":
        decode = c.cast(base.dequantize_row_q8_K, c.c_void_p).value
    assert decode and qcpu.from_float
    row_bytes = width // qt.block * qt.size
    packed = np.empty((len(flat), row_bytes), np.uint8)
    decoded = np.empty_like(flat)
    quantize, dequantize = FromFloat(qcpu.from_float), ToFloat(decode)
    for row in range(len(flat)):
        quantize(flat[row].ctypes.data, packed[row].ctypes.data, width)
        dequantize(packed[row].ctypes.data, decoded[row].ctypes.data, width)
    return decoded.reshape(values.shape), packed, wt

state, info = load_gguf_state_dict(checkpoint, text_model=True, dequant_dtype=torch.float32)
meta = info.metadata
config = {"vocab_size": state["model.embed_tokens.weight"].shape[0]}
for target, source in {
    "hidden_size": "embedding_length", "intermediate_size": "feed_forward_length",
    "num_hidden_layers": "block_count", "num_attention_heads": "attention.head_count",
    "num_key_value_heads": "attention.head_count_kv", "max_position_embeddings": "context_length",
    "rms_norm_eps": "attention.layer_norm_rms_epsilon", "rope_theta": "rope.freq_base",
}.items():
    config[target] = meta["qwen3." + source]
model = Qwen3_8B(config, torch.float32, "cpu", GGUFOps).eval()
state["model.lm_head.weight"] = state.pop("lm_head.weight")
model.load_state_dict(state, strict=True)
ids = json.loads(Path(prefix + "-result.json").read_text())["prompt_ids"]
captured = {}

class FirstLayerDone(Exception):
    pass

def capture(name, abort=False):
    def hook(module, inputs, output):
        value = output[0] if isinstance(output, tuple) else output
        captured[name] = value.detach().clone()
        if abort:
            raise FirstLayerDone()
    return hook

layer = model.model.layers[0]
handles = [module.register_forward_hook(capture(name)) for name, module in (
    ("embedding", model.model.embed_tokens), ("attn_norm", layer.input_layernorm),
    ("qproj", layer.self_attn.q_proj), ("kproj", layer.self_attn.k_proj),
    ("vproj", layer.self_attn.v_proj), ("qnorm", layer.self_attn.q_norm),
    ("knorm", layer.self_attn.k_norm), ("ffn_norm", layer.post_attention_layernorm),
)]
handles.append(layer.register_forward_hook(capture("layer_out", abort=True)))
try:
    model.model(torch.tensor([ids]), dtype=torch.float32)
except FirstLayerDone:
    pass
finally:
    for handle in handles:
        handle.remove()
assert "layer_out" in captured
observations = {}
for name, refname in (("embedding", "embd"), ("attn_norm", "attn_norm-0"),
                       ("qproj", "Qcur-0"), ("kproj", "Kcur-0"),
                       ("vproj", "Vcur-0"), ("ffn_norm", "ffn_norm-0"),
                       ("layer_out", "l_out-0")):
    actual = captured[name].squeeze(0).numpy()
    expected = reference(refname).reshape(actual.shape)
    observations[name] = metric(actual, expected)

weight = state["model.layers.0.self_attn.q_proj.weight"]
reader = gguf.GGUFReader(checkpoint)
raw = next(t for t in reader.tensors if t.name == "blk.0.attn_q.weight")
packed_weight = np.ascontiguousarray(raw.data.view(np.uint8)).reshape(weight.shape[0], -1)
native_weight = np.empty(tuple(weight.shape), np.float32)
native_decode = ToFloat(base.ggml_get_type_traits(int(weight.ggml_type)).contents.to_float)
native_decode(packed_weight.ctypes.data, native_weight.ctypes.data, native_weight.size)
decoded_weight = decode_gguf_tensor(weight, dtype=torch.float32).numpy()
observations["qweight_native_decode"] = metric(decoded_weight, native_weight)
observations["qweight_numpy_decode"] = metric(decoded_weight, gguf.quants.dequantize(raw.data, raw.tensor_type))
refinput = reference("qinput")
dense_projection = torch.nn.functional.linear(torch.from_numpy(refinput), torch.from_numpy(native_weight)).numpy()
observations["qproj_same_reference_input_f32"] = metric(dense_projection, reference("Qcur-0"))
rounded, qinput, wt = roundtrip(refinput, weight.ggml_type)
observations["reference_input_activation_quantization"] = metric(rounded, refinput)
dot = Dot(wt.vec_dot)
dot_output = np.empty((len(refinput), weight.shape[0]), np.float32)
for token in range(len(refinput)):
    for row in range(weight.shape[0]):
        dot(weight.shape[1], dot_output[token, row:row + 1].ctypes.data, 0,
            packed_weight[row].ctypes.data, 0, qinput[token].ctypes.data, 0, 1)
observations["native_vecdot_same_reference_input"] = metric(dot_output, reference("Qcur-0"))
rounded_projection = torch.nn.functional.linear(torch.from_numpy(rounded), torch.from_numpy(native_weight)).numpy()
observations["qproj_native_activation_roundtrip_f32"] = metric(rounded_projection, reference("Qcur-0"))

def align_activation(module, inputs):
    if isinstance(module.weight, GGUFWeightTensor):
        rounded, _, _ = roundtrip(inputs[0].numpy(), module.weight.ggml_type)
        return (torch.from_numpy(rounded), *inputs[1:])

handles = [module.register_forward_pre_hook(align_activation) for module in model.modules()
           if isinstance(module, GGUFOps.Linear)]
handles.extend(module.register_forward_hook(capture(name)) for name, module in (
    ("qproj", layer.self_attn.q_proj), ("qnorm", layer.self_attn.q_norm),
    ("knorm", layer.self_attn.k_norm), ("attention_out", layer.self_attn),
    ("ffn_norm", layer.post_attention_layernorm), ("layer_out", layer),
))
try:
    hidden, _ = model.model(torch.tensor([ids]), dtype=torch.float32)
    aligned_logits = model.logits(hidden)[0, -1].numpy()
finally:
    for handle in handles:
        handle.remove()
reference_logits = np.fromfile(prefix + "-logits.f32", np.float32)
observations["full_first_logits_native_activation_precision"] = metric(aligned_logits, reference_logits)
for name, refname in (("qproj", "Qcur-0"),
                       ("ffn_norm", "ffn_norm-0"), ("layer_out", "l_out-0")):
    actual = captured[name].squeeze(0).numpy()
    observations["aligned_" + name] = metric(actual, reference(refname).reshape(actual.shape))
observations["aligned_attention_out"] = metric(
    captured["attention_out"].squeeze(0).numpy(), reference("ffn_inp-0") - reference("embd"))
for name, refname in (("qnorm", "Qcur_normed-0"), ("knorm", "Kcur_normed-0")):
    actual = captured[name].squeeze(0).transpose(0, 1).numpy()
    observations["aligned_" + name] = metric(actual, reference(refname).reshape(actual.shape))
result = {"checkpoint": checkpoint, "config": config, "torch_compute_dtype": "float32",
          "reference_kv_dtype": "float32", "query_weight_type": weight.ggml_type.name,
          "query_cpu_activation_type": base.ggml_get_type_traits(wt.vec_type).contents.name.decode(),
          "observations": observations,
          "scope": "CPU diagnostic hooks and existing native GGML quantize/dequantize/dot APIs; no decoder or model edits"}
Path(prefix + "-attribution.json").write_text(json.dumps(result, indent=2))
sys.stdout.write(json.dumps(result, indent=2) + "\n")
