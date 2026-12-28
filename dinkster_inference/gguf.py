"""GGUF loading and GGML block decoding."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, replace
from types import MappingProxyType

import gguf
import torch
from sentencepiece import sentencepiece_model_pb2

from . import utils


class GGUFError(ValueError):
    pass


GGUF_RESIDENCY_MODES = ("memory", "balanced", "eager")

GGUF_BLOCK_SHAPES = MappingProxyType(
    {
        "Q4_0": (32, 18),
        "Q5_0": (32, 22),
        "Q8_0": (32, 34),
        "Q2_K": (256, 84),
        "Q3_K": (256, 110),
        "Q4_K": (256, 144),
        "Q5_K": (256, 176),
        "Q6_K": (256, 210),
        "IQ4_XS": (256, 136),
    }
)


def _fp16_column(blocks, offset, dtype):
    return blocks[:, offset : offset + 2].contiguous().view(torch.float16).to(dtype)


def decode_q8_0_blocks(blocks, logical_shape, dtype=torch.float32):
    scales = blocks[:, :2].contiguous().view(torch.float16).to(dtype)
    quants = blocks[:, 2:].contiguous().view(torch.int8)
    return (quants * scales).reshape(logical_shape)


def decode_q4_0_blocks(blocks, logical_shape, dtype=torch.float32):
    scales = _fp16_column(blocks, 0, dtype)
    packed = blocks[:, 2:]
    quants = torch.cat((packed & 0x0F, packed >> 4), dim=1).to(dtype)
    return quants.sub_(8.0).mul_(scales).reshape(logical_shape)


def decode_q5_0_blocks(blocks, logical_shape, dtype=torch.float32):
    bits = torch.arange(32, device=blocks.device)
    high = (blocks[:, 2:6][:, bits // 8] >> (bits % 8)) & 1
    packed = blocks[:, 6:]
    low = torch.cat((packed & 15, packed >> 4), dim=1)
    quants = (low | (high << 4)).to(dtype) - 16
    return quants.mul_(_fp16_column(blocks, 0, dtype)).reshape(logical_shape)


def decode_q2_k_blocks(blocks, logical_shape, dtype=torch.float32):
    scales = blocks[:, :16]
    d = _fp16_column(blocks, 80, dtype)
    dmin = _fp16_column(blocks, 82, dtype)
    shifts = torch.arange(0, 8, 2, dtype=torch.uint8, device=blocks.device).reshape(1, 1, 4, 1)
    q = ((blocks[:, 16:80].reshape(-1, 2, 1, 32) >> shifts) & 3).reshape(-1, 16, 16).to(dtype)
    factors = (d * (scales & 15).to(dtype)).reshape(-1, 16, 1)
    mins = (dmin * (scales >> 4).to(dtype)).reshape(-1, 16, 1)
    return q.mul_(factors).sub_(mins).reshape(logical_shape)


def decode_q3_k_blocks(blocks, logical_shape, dtype=torch.float32):
    scales = blocks[:, 96:108]
    shifts = torch.arange(0, 8, 2, dtype=torch.uint8, device=blocks.device)
    low_scales = torch.cat((scales[:, :8] & 15, scales[:, :8] >> 4), dim=1)
    high_scales = ((scales[:, 8:].unsqueeze(1) >> shifts.reshape(1, 4, 1)) & 3).reshape(-1, 16)
    signed_scales = ((low_scales | (high_scales << 4)).to(dtype) - 32).reshape(-1, 16, 1)
    factors = signed_scales * _fp16_column(blocks, 108, dtype).reshape(-1, 1, 1)
    low = ((blocks[:, 32:96].reshape(-1, 2, 1, 32) >> shifts.reshape(1, 1, 4, 1)) & 3)
    high_shifts = torch.arange(8, dtype=torch.uint8, device=blocks.device).reshape(1, 8, 1)
    high = ((blocks[:, :32].unsqueeze(1) >> high_shifts) & 1).reshape(-1, 16, 16)
    q = low.reshape(-1, 16, 16).to(dtype) - ((high ^ 1) << 2).to(dtype)
    return q.mul_(factors).reshape(logical_shape)


def decode_iq4_xs_blocks(blocks, logical_shape, dtype=torch.float32):
    high_bits = blocks[:, 2].to(torch.int32) | (blocks[:, 3].to(torch.int32) << 8)
    shifts = torch.arange(0, 16, 2, dtype=torch.int32, device=blocks.device).reshape(1, 8)
    high = ((high_bits.unsqueeze(1) >> shifts) & 3).to(torch.uint8)
    low = torch.stack((blocks[:, 4:8] & 15, blocks[:, 4:8] >> 4), dim=2).reshape(-1, 8)
    scales = (low | (high << 4)).to(dtype) - 32
    factors = (scales * _fp16_column(blocks, 0, dtype)).reshape(-1, 8, 1)
    packed = blocks[:, 8:].reshape(-1, 8, 16)
    indices = torch.cat((packed & 15, packed >> 4), dim=2)
    values = torch.tensor(
        (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113),
        dtype=dtype, device=blocks.device,
    )
    return values[indices.long()].mul_(factors).reshape(logical_shape)


def _kquant_scale_mins(blocks, dtype):
    d = _fp16_column(blocks, 0, dtype)
    dmin = _fp16_column(blocks, 2, dtype)
    packed = blocks[:, 4:16]
    low, mid, high = packed[:, 0:4], packed[:, 4:8], packed[:, 8:12]
    scales = torch.cat((low & 0x3F, (high & 0x0F) | ((low >> 6) << 4)), dim=1)
    mins = torch.cat((mid & 0x3F, (high >> 4) | ((mid >> 6) << 4)), dim=1)
    return d * scales.to(dtype), dmin * mins.to(dtype)


def decode_q4_k_blocks(blocks, logical_shape, dtype=torch.float32):
    group_scales, group_mins = _kquant_scale_mins(blocks, dtype)
    quants = blocks[:, 16:].reshape(-1, 4, 1, 32)
    q = torch.cat((quants & 0x0F, quants >> 4), dim=2).to(dtype)
    scales = group_scales.reshape(-1, 4, 2, 1)
    mins = group_mins.reshape(-1, 4, 2, 1)
    return q.mul_(scales).sub_(mins).reshape(logical_shape)


def decode_q5_k_blocks(blocks, logical_shape, dtype=torch.float32):
    group_scales, group_mins = _kquant_scale_mins(blocks, dtype)
    high = blocks[:, 16:48].reshape(-1, 1, 1, 32)
    low = blocks[:, 48:].reshape(-1, 4, 1, 32)
    shifts = torch.arange(8, dtype=torch.uint8, device=blocks.device).reshape(1, 4, 2, 1)
    bits = (high >> shifts) & 1
    q = (torch.cat((low & 0x0F, low >> 4), dim=2) | (bits << 4)).to(dtype)
    scales = group_scales.reshape(-1, 4, 2, 1)
    mins = group_mins.reshape(-1, 4, 2, 1)
    return q.mul_(scales).sub_(mins).reshape(logical_shape)


def decode_q6_k_blocks(blocks, logical_shape, dtype=torch.float32):
    low = blocks[:, :128].reshape(-1, 2, 2, 32)
    high = blocks[:, 128:192].reshape(-1, 2, 32)
    scales = blocks[:, 192:208].contiguous().view(torch.int8)
    d = _fp16_column(blocks, 208, dtype)
    low_a, low_b = low[:, :, 0], low[:, :, 1]
    q = (
        torch.stack(
            (
                (low_a & 0x0F) | ((high & 3) << 4),
                (low_b & 0x0F) | (((high >> 2) & 3) << 4),
                (low_a >> 4) | (((high >> 4) & 3) << 4),
                (low_b >> 4) | (((high >> 6) & 3) << 4),
            ),
            dim=2,
        ).to(dtype)
        - 32.0
    )
    group_scales = scales.reshape(-1, 2, 4, 2).to(dtype).repeat_interleave(16, dim=3)
    group_scales.mul_(d.reshape(-1, 1, 1, 1))
    return q.mul_(group_scales).reshape(logical_shape)


GGUF_BLOCK_DECODERS = MappingProxyType(
    {
        "Q4_0": decode_q4_0_blocks,
        "Q5_0": decode_q5_0_blocks,
        "Q8_0": decode_q8_0_blocks,
        "Q2_K": decode_q2_k_blocks,
        "Q3_K": decode_q3_k_blocks,
        "Q4_K": decode_q4_k_blocks,
        "Q5_K": decode_q5_k_blocks,
        "Q6_K": decode_q6_k_blocks,
        "IQ4_XS": decode_iq4_xs_blocks,
    }
)


class GGUFWeightTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data, *, ggml_type, tensor_shape, dequant_dtype=None):
        return torch.Tensor._make_subclass(cls, data, False)

    def __init__(self, data, *, ggml_type, tensor_shape, dequant_dtype=None):
        self.ggml_type = ggml_type
        self.tensor_shape = torch.Size(tensor_shape)
        self.dequant_dtype = dequant_dtype

    @property
    def shape(self):
        return self.tensor_shape

    def to(self, *args, **kwargs):
        # Module dtype changes must not reinterpret packed bytes as numbers.
        parse_options = {key: value for key, value in kwargs.items() if key != "copy"}
        device, _, non_blocking, memory_format = torch._C._nn._parse_to(*args, **parse_options)
        options = {"device": device, "non_blocking": non_blocking,
                   "copy": kwargs.get("copy", False)}
        if memory_format is not None:
            options["memory_format"] = memory_format
        data = self.as_subclass(torch.Tensor).to(**options)
        return GGUFWeightTensor(data, ggml_type=self.ggml_type, tensor_shape=self.tensor_shape, dequant_dtype=self.dequant_dtype)

    def clone(self, *args, **kwargs):
        data = self.as_subclass(torch.Tensor).clone(*args, **kwargs)
        return GGUFWeightTensor(data, ggml_type=self.ggml_type, tensor_shape=self.tensor_shape, dequant_dtype=self.dequant_dtype)

    def detach(self):
        return self


def is_encoded_gguf_tensor(tensor):
    return isinstance(tensor, GGUFWeightTensor)


def decode_gguf_tensor(tensor, dtype=None):
    if not is_encoded_gguf_tensor(tensor):
        return tensor
    type_name = tensor.ggml_type.name
    shape = GGUF_BLOCK_SHAPES.get(type_name)
    if shape is None:
        raise GGUFError(f"unsupported encoded GGML type: {type_name}")
    block_elements, block_bytes = shape
    elements = tensor.tensor_shape.numel()
    if elements % block_elements:
        raise GGUFError(f"{type_name} tensor shape does not align to {block_elements} elements")
    raw = tensor.as_subclass(torch.Tensor).view(torch.uint8)
    if raw.numel() != elements // block_elements * block_bytes:
        raise GGUFError(f"{type_name} tensor byte count does not match its logical shape")
    blocks = raw.reshape(-1, block_bytes)
    decode_dtype = tensor.dequant_dtype
    if decode_dtype == "target":
        decode_dtype = dtype or torch.float32
    elif decode_dtype is None:
        decode_dtype = (dtype or torch.float32) if type_name == "Q8_0" else torch.float32
    if dtype is not None and dtype != torch.float32:
        if type_name == "Q8_0" and decode_dtype == dtype:
            return decode_q8_0_blocks(blocks, tensor.tensor_shape, dtype=decode_dtype)
        output = torch.empty(elements, dtype=dtype, device=blocks.device)
        blocks_per_chunk = max(1, (16 * 1024 * 1024) // (block_elements * 4))
        for start in range(0, blocks.shape[0], blocks_per_chunk):
            chunk = blocks[start : start + blocks_per_chunk]
            decoded = GGUF_BLOCK_DECODERS[type_name](
                chunk, (chunk.shape[0] * block_elements,), dtype=decode_dtype,
            )
            first = start * block_elements
            output[first : first + decoded.numel()].copy_(decoded)
        return output.reshape(tensor.tensor_shape)
    return GGUF_BLOCK_DECODERS[type_name](blocks, tuple(tensor.tensor_shape), dtype=decode_dtype).to(dtype=dtype)


def decode_gguf_rows(tensor, rows, dtype=None):
    if not is_encoded_gguf_tensor(tensor) or len(tensor.tensor_shape) != 2:
        raise GGUFError("GGUF row decode requires an encoded matrix")
    type_name = tensor.ggml_type.name
    shape = GGUF_BLOCK_SHAPES.get(type_name)
    if shape is None:
        raise GGUFError(f"unsupported encoded GGML type: {type_name}")
    block_elements, block_bytes = shape
    row_width = tensor.tensor_shape[1]
    if row_width % block_elements:
        raise GGUFError(f"{type_name} matrix rows do not align to {block_elements} elements")
    blocks_per_row = row_width // block_elements
    raw = tensor.as_subclass(torch.Tensor).view(torch.uint8).reshape(-1, block_bytes)
    offsets = torch.arange(blocks_per_row, device=rows.device)
    block_indices = (rows.reshape(-1, 1) * blocks_per_row + offsets).reshape(-1)
    blocks = raw.index_select(0, block_indices)
    decode_dtype = tensor.dequant_dtype
    if decode_dtype == "target":
        decode_dtype = dtype or torch.float32
    elif decode_dtype is None:
        decode_dtype = (dtype or torch.float32) if type_name == "Q8_0" else torch.float32
    return GGUF_BLOCK_DECODERS[type_name](blocks, (rows.numel(), row_width), dtype=decode_dtype).to(dtype=dtype)


@dataclass(frozen=True)
class GGUFLoadInfo:
    architecture: str
    residency_mode: str
    decoded_budget_bytes: int
    decoded_weight_bytes: int
    encoded_weight_bytes: int
    metadata: dict[str, object]


_TEXT_ARCHITECTURES = frozenset({"t5", "t5encoder", "qwen3"})
_T5_REPLACEMENTS = {
    "enc.": "encoder.",
    ".blk.": ".block.",
    "token_embd": "shared",
    "output_norm": "final_layer_norm",
    "attn_q": "layer.0.SelfAttention.q",
    "attn_k": "layer.0.SelfAttention.k",
    "attn_v": "layer.0.SelfAttention.v",
    "attn_o": "layer.0.SelfAttention.o",
    "attn_norm": "layer.0.layer_norm",
    "attn_rel_b": "layer.0.SelfAttention.relative_attention_bias",
    "ffn_up": "layer.1.DenseReluDense.wi_1",
    "ffn_down": "layer.1.DenseReluDense.wo",
    "ffn_gate": "layer.1.DenseReluDense.wi_0",
    "ffn_norm": "layer.1.layer_norm",
}
_DECODER_REPLACEMENTS = {
    "blk.": "model.layers.",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "attn_output": "self_attn.o_proj",
    "attn_norm": "input_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_norm": "post_attention_layernorm",
    "token_embd": "model.embed_tokens",
    "output_norm": "model.norm",
    "output.weight": "lm_head.weight",
}


def _field(reader, name, expected_type):
    value = reader.get_field(name)
    if value is None:
        return None
    if expected_type is str:
        if len(value.types) != 1 or value.types[0] != gguf.GGUFValueType.STRING:
            raise GGUFError(f"GGUF field {name!r} must be a string")
        return str(value.parts[value.data[-1]], encoding="utf-8")
    return expected_type(value.parts[value.data[-1]].item())


def _list_field(reader, name, expected_type):
    value = reader.get_field(name)
    if value is None:
        raise GGUFError(f"missing GGUF field {name!r}")
    if expected_type is str:
        return tuple(str(value.parts[index], encoding="utf-8") for index in value.data)
    return tuple(expected_type(value.parts[index][0]) for index in value.data)


def _metadata(reader):
    output = {}
    scalar_types = {
        gguf.GGUFValueType.STRING: lambda value: str(value, "utf-8"),
        gguf.GGUFValueType.UINT8: int,
        gguf.GGUFValueType.INT8: int,
        gguf.GGUFValueType.UINT16: int,
        gguf.GGUFValueType.INT16: int,
        gguf.GGUFValueType.UINT32: int,
        gguf.GGUFValueType.INT32: int,
        gguf.GGUFValueType.UINT64: int,
        gguf.GGUFValueType.INT64: int,
        gguf.GGUFValueType.FLOAT32: float,
        gguf.GGUFValueType.FLOAT64: float,
        gguf.GGUFValueType.BOOL: bool,
    }
    for name in reader.fields:
        field = reader.get_field(name)
        if len(field.types) != 1 or field.types[0] not in scalar_types:
            continue
        value = field.parts[field.data[-1]]
        if field.types[0] != gguf.GGUFValueType.STRING:
            value = value.item()
        output[name] = scalar_types[field.types[0]](value)
    return output


def _umt5_tokenizer(reader):
    if _field(reader, "tokenizer.ggml.model", str) != "t5":
        raise GGUFError("UMT5 GGUF tokenizer metadata is not a T5 sentencepiece model")
    tokenizer = sentencepiece_model_pb2.ModelProto()
    tokenizer.trainer_spec.model_type = 1
    tokenizer.normalizer_spec.add_dummy_prefix = _field(
        reader, "tokenizer.ggml.add_space_prefix", bool
    )
    tokenizer.normalizer_spec.remove_extra_whitespaces = _field(
        reader, "tokenizer.ggml.remove_extra_whitespaces", bool
    )
    tokens = _list_field(reader, "tokenizer.ggml.tokens", str)
    scores = _list_field(reader, "tokenizer.ggml.scores", float)
    token_types = _list_field(reader, "tokenizer.ggml.token_type", int)
    if len(tokens) != len(scores) or len(tokens) != len(token_types):
        raise GGUFError("UMT5 GGUF tokenizer arrays have different lengths")
    for text, score, token_type in zip(tokens, scores, token_types):
        piece = tokenizer.SentencePiece()
        piece.piece = text
        piece.score = score
        piece.type = token_type
        tokenizer.pieces.append(piece)
    tokenizer.trainer_spec.byte_fallback = True
    tokenizer.trainer_spec.vocab_size = len(tokens)
    tokenizer.trainer_spec.max_sentence_length = 4096
    tokenizer.trainer_spec.eos_id = _field(reader, "tokenizer.ggml.eos_token_id", int)
    tokenizer.trainer_spec.pad_id = _field(reader, "tokenizer.ggml.padding_token_id", int)
    return torch.tensor(tuple(tokenizer.SerializeToString()), dtype=torch.uint8)


def _logical_shape(reader, tensor):
    field_name = f"comfy.gguf.orig_shape.{tensor.name}"
    field = reader.get_field(field_name)
    if field is None:
        return torch.Size(int(value) for value in reversed(tensor.shape))
    if (
        len(field.types) != 2
        or field.types[0] != gguf.GGUFValueType.ARRAY
        or field.types[1] != gguf.GGUFValueType.INT32
    ):
        raise GGUFError(f"GGUF field {field_name!r} must be an INT32 array")
    return torch.Size(int(field.parts[index][0]) for index in field.data)


def _model_key(name, *, prefix, has_prefix, text_model, architecture):
    if has_prefix:
        if not name.startswith(prefix):
            return None
        name = name[len(prefix) :]
    if text_model:
        replacements = _DECODER_REPLACEMENTS if architecture == "qwen3" else _T5_REPLACEMENTS
        for source, target in replacements.items():
            name = name.replace(source, target)
    return name


def _decoded_budget(load_device, encoded_bytes):
    from . import model_management

    free = model_management.get_free_memory(load_device)
    return max(0, int(free - model_management.minimum_inference_memory() - encoded_bytes))


def is_gguf_file(path):
    with open(path, "rb") as stream:
        return stream.read(4) == b"GGUF"


class GGUFBalancedResidency:
    def __init__(self, info, decoded_dtype, decoded_budget_bytes):
        self.info = info
        self.decoded_dtype = decoded_dtype
        self.decoded_budget_bytes = decoded_budget_bytes
        self.baseline_bytes = None
        self.decoded_bytes = 0
        self.growth_bytes = 0
        self.loaded_memory_target = -1

    def on_model_load_target(self, model_patcher, loaded_memory_target):
        target = float("inf") if loaded_memory_target == 0 else loaded_memory_target
        if target <= self.loaded_memory_target:
            return
        self.loaded_memory_target = target
        if self.baseline_bytes is None:
            self.baseline_bytes = model_patcher.model_size()
        growth_budget = None
        if loaded_memory_target > 0:
            growth_budget = max(0, int(loaded_memory_target - self.baseline_bytes))

        changed = False
        for name, parameter in model_patcher.model.named_parameters():
            if not is_encoded_gguf_tensor(parameter):
                continue
            decoded_size = parameter.shape.numel() * torch.empty(
                (), dtype=self.decoded_dtype
            ).element_size()
            growth = decoded_size - parameter.nbytes
            if self.decoded_bytes + decoded_size > self.decoded_budget_bytes:
                continue
            if growth_budget is not None and self.growth_bytes + growth > growth_budget:
                continue
            decoded = decode_gguf_tensor(parameter, dtype=self.decoded_dtype)
            utils.set_attr_param(model_patcher.model, name, decoded)
            self.decoded_bytes += decoded_size
            self.growth_bytes += growth
            changed = True

        if changed:
            model_patcher.size = 0
        info = replace(
            self.info,
            decoded_weight_bytes=self.decoded_bytes,
        )
        self.info = info
        model_patcher.attachments["gguf"] = info


def apply_gguf_residency(
    state_dict,
    info,
    *,
    residency_mode,
    decoded_dtype,
    decoded_budget_bytes=None,
    load_device=None,
):
    if residency_mode not in GGUF_RESIDENCY_MODES:
        raise GGUFError(
            f"unknown GGUF residency mode {residency_mode!r}; expected one of {GGUF_RESIDENCY_MODES}"
        )
    if decoded_budget_bytes is not None and (
        type(decoded_budget_bytes) is not int or decoded_budget_bytes < 0
    ):
        raise GGUFError("decoded GGUF budget must be a non-negative byte count")

    element_size = torch.empty((), dtype=decoded_dtype).element_size()
    decoded_sizes = {
        key: value.tensor_shape.numel() * element_size
        for key, value in state_dict.items()
        if is_encoded_gguf_tensor(value)
    }
    if residency_mode == "memory":
        budget = 0
    elif residency_mode == "eager":
        budget = sum(decoded_sizes.values())
    elif decoded_budget_bytes is None:
        if load_device is None:
            from . import model_management

            load_device = model_management.get_torch_device()
        budget = _decoded_budget(load_device, info.encoded_weight_bytes)
    else:
        budget = decoded_budget_bytes

    decoded = 0
    for key, decoded_size in decoded_sizes.items():
        if decoded + decoded_size <= budget:
            state_dict[key] = decode_gguf_tensor(state_dict[key], dtype=decoded_dtype)
            decoded += decoded_size
    return state_dict, replace(
        info,
        residency_mode=residency_mode,
        decoded_budget_bytes=budget,
        decoded_weight_bytes=decoded,
    )


def load_gguf_state_dict(
    path,
    *,
    text_model=False,
    residency_mode="memory",
    decoded_budget_bytes=None,
    load_device=None,
    decoded_dtype=torch.float32,
    dequant_dtype=None,
):
    if dequant_dtype == "default":
        dequant_dtype = torch.float16
    if dequant_dtype not in (None, "target", torch.float32, torch.float16, torch.bfloat16):
        raise GGUFError("GGUF decode precision must be default, target, float32, float16 or bfloat16")
    if residency_mode not in GGUF_RESIDENCY_MODES:
        raise GGUFError(
            f"unknown GGUF residency mode {residency_mode!r}; expected one of {GGUF_RESIDENCY_MODES}"
        )
    if decoded_budget_bytes is not None and (
        type(decoded_budget_bytes) is not int or decoded_budget_bytes < 0
    ):
        raise GGUFError("decoded GGUF budget must be a non-negative byte count")

    reader = gguf.GGUFReader(path)
    architecture = _field(reader, "general.architecture", str)
    if text_model and architecture not in _TEXT_ARCHITECTURES:
        raise GGUFError(f"unsupported GGUF text encoder architecture: {architecture!r}")

    prefix = "model.diffusion_model."
    names = {tensor.name for tensor in reader.tensors}
    has_prefix = not text_model and any(name.startswith(prefix) for name in names)
    tensors = []
    encoded_total = 0
    for tensor in reader.tensors:
        key = _model_key(
            tensor.name, prefix=prefix, has_prefix=has_prefix, text_model=text_model,
            architecture=architecture,
        )
        if key is None:
            continue
        shape = _logical_shape(reader, tensor)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            data = torch.from_numpy(tensor.data)
        type_name = tensor.tensor_type.name
        if type_name in ("F32", "F16"):
            value = data.view(*shape)
        elif type_name == "BF16":
            value = (data.view(torch.int16).to(torch.int32) << 16).view(torch.float32).reshape(shape)
        elif type_name in GGUF_BLOCK_DECODERS:
            value = GGUFWeightTensor(data, ggml_type=tensor.tensor_type, tensor_shape=shape, dequant_dtype=dequant_dtype)
            encoded_total += data.nbytes
        else:
            raise GGUFError(f"unsupported GGML type {type_name!r} for tensor {tensor.name!r}")
        tensors.append((key, value))

    state_dict = {}
    quant_counts = {}
    for key, value in tensors:
        if is_encoded_gguf_tensor(value):
            type_name = value.ggml_type.name
            quant_counts[type_name] = quant_counts.get(type_name, 0) + 1
        state_dict[key] = value
    embedding = state_dict.get("shared.weight")
    if text_model and embedding is not None and embedding.shape == (256384, 4096):
        # UMT5 needs its embedded vocabulary; standard T5 uses the bundled tokenizer.
        state_dict["spiece_model"] = _umt5_tokenizer(reader)

    logging.info(
        "GGUF types: %s",
        ", ".join(f"{name} ({count})" for name, count in sorted(quant_counts.items())),
    )
    info = GGUFLoadInfo(
        architecture=architecture,
        residency_mode="memory",
        decoded_budget_bytes=0,
        decoded_weight_bytes=0,
        encoded_weight_bytes=encoded_total,
        metadata=_metadata(reader),
    )
    return apply_gguf_residency(
        state_dict,
        info,
        residency_mode=residency_mode,
        decoded_dtype=decoded_dtype,
        decoded_budget_bytes=decoded_budget_bytes,
        load_device=load_device,
    )
