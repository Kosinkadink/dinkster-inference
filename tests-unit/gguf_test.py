import struct

import gguf
import numpy as np
import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.gguf import load_gguf_state_dict
from dinkster_inference.gguf_ops import GGUFOps
from dinkster_inference.model_patcher import ModelPatcher
from dinkster_inference.weight_adapter.lora import LoRAAdapter


@pytest.mark.parametrize("operation", ["linear", "embedding"])
def test_packed_gguf_lowvram_callback_restores_bytes_after_failure(operation):
    from dinkster_inference.gguf import GGUFWeightTensor
    from dinkster_inference.model_patcher import LowVramPatch

    values = torch.arange(-16, 48, dtype=torch.int8).reshape(2, 32)
    packed = torch.cat((torch.tensor(list(struct.pack("<e", 0.5)), dtype=torch.uint8).expand(2, 2), values.view(torch.uint8)), dim=1)
    weight = GGUFWeightTensor(packed, ggml_type=gguf.GGMLQuantizationType.Q8_0, tensor_shape=(2, 32))
    layer = GGUFOps.Linear(32, 2, bias=False, dtype=torch.float32) if operation == "linear" else GGUFOps.Embedding(2, 32, dtype=torch.float32)
    layer.load_state_dict({"weight": weight})
    model = torch.nn.Sequential(layer)
    patcher = ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    assert patcher.model_size() == 68
    patched = patcher.clone()
    delta = torch.arange(64, dtype=torch.float32).reshape(2, 32) / 8
    patched.add_patches({"0.weight": ("diff", (delta,))})
    inputs = torch.arange(32, dtype=torch.float32).reshape(1, 32) / 16 if operation == "linear" else torch.tensor([[1, 0, 1]])

    def run():
        return layer(inputs) if operation == "linear" else layer(inputs, out_dtype=torch.float32)

    def expected(w):
        return torch.nn.functional.linear(inputs, w) if operation == "linear" else w[inputs]

    decoded = values.float() * 0.5
    torch.testing.assert_close(run(), expected(decoded))
    layer.weight_lowvram_function = LowVramPatch("0.weight", patched.patches)
    torch.testing.assert_close(run(), expected(decoded + delta))
    layer.weight_function = [lambda w: w * 2]
    for _ in range(2):
        torch.testing.assert_close(run(), expected((decoded + delta) * 2))

    def fail(w):
        w.add_(100)
        raise RuntimeError("patch failed")

    layer.weight_lowvram_function = fail
    with pytest.raises(RuntimeError, match="patch failed"):
        run()
    layer.weight_lowvram_function = None
    layer.weight_function = []
    torch.testing.assert_close(run(), expected(decoded))
    torch.testing.assert_close(layer.weight.as_subclass(torch.Tensor), packed, rtol=0, atol=0)
    if operation == "linear":
        layer.bias = torch.nn.Parameter(torch.tensor([3.0, -4.0]), requires_grad=False)
        layer.bias_lowvram_function = fail
        with pytest.raises(RuntimeError, match="patch failed"):
            run()
        layer.bias_lowvram_function = None
        torch.testing.assert_close(run(), expected(decoded) + torch.tensor([3.0, -4.0]))
    assert patcher.patches == {}


@pytest.mark.parametrize("mode,budget", [("memory", None), ("balanced", 128), ("eager", None)])
def test_gguf_linear_and_embedding_preserve_values_after_cast_and_clone(tmp_path, mode, budget):
    values = np.arange(-32, 32, dtype=np.int8).reshape(2, 32)
    scales = (0.5, -1.25)
    blocks = np.array([
        list(struct.pack("<e", scale)) + list(row.view(np.uint8))
        for scale, row in zip(scales, values)
    ], dtype=np.uint8)
    path = tmp_path / "weights.gguf"
    writer = gguf.GGUFWriter(path, "flux")
    writer.add_tensor("projection.weight", blocks, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    state, info = load_gguf_state_dict(
        path, residency_mode=mode, decoded_budget_bytes=budget, decoded_dtype=torch.float16
    )
    weight = state["projection.weight"].to(dtype=torch.float16, device="cpu", copy=True).clone()
    linear = GGUFOps.Linear(32, 2, bias=False, dtype=torch.float16)
    embedding = GGUFOps.Embedding(2, 32, dtype=torch.float16)
    linear.load_state_dict({"weight": weight})
    embedding.load_state_dict({"weight": weight})
    expected = torch.tensor(values.astype(np.float32) * np.array(scales)[:, None], dtype=torch.float16)
    inputs = torch.arange(96, dtype=torch.float16).reshape(3, 32) / 32
    tokens = torch.tensor([[1, 0, 1]])

    torch.testing.assert_close(linear(inputs), torch.nn.functional.linear(inputs, expected), rtol=0, atol=0)
    torch.testing.assert_close(embedding(tokens, out_dtype=torch.float16), expected[tokens], rtol=0, atol=0)

    model = torch.nn.Sequential(linear)
    patcher = ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    patcher.attachments["gguf"] = info
    original_bytes = 68 if mode == "memory" else 128
    assert patcher.model_size() == original_bytes
    patched = patcher.clone()
    patched.weight_inplace_update = True
    delta = torch.full((2, 32), 0.5, dtype=torch.float16)
    patched.add_patches({"0.weight": ("diff", (delta,))})
    for target in (1024 * 1024, 700, 1):
        patched.patch_model(torch.device("cpu"), lowvram_model_memory=target)
        resident = target > 700
        resident_bytes = (256 if mode == "memory" else 128) if resident else 0
        assert patched.loaded_size() == resident_bytes
        assert patched.model_size() == (resident_bytes or original_bytes)
        assert patcher.model_size() == patched.model_size()
        torch.testing.assert_close(model(inputs), torch.nn.functional.linear(inputs, expected + delta), rtol=0, atol=0)
        if resident:
            assert patched.partially_unload(torch.device("cpu"), 1) == resident_bytes
            assert patched.loaded_size() == 0
            torch.testing.assert_close(model(inputs), torch.nn.functional.linear(inputs, expected + delta), rtol=0, atol=0)
        patched.unpatch_model(torch.device("cpu"))
        assert patched.model_size() == original_bytes
        torch.testing.assert_close(model(inputs), torch.nn.functional.linear(inputs, expected), rtol=0, atol=0)


def test_decode_precision_stays_with_each_loaded_model_after_cast_and_clone(tmp_path):
    blocks = np.array([
        list(struct.pack("<e", 1.00390625)) + [31] * 32,
    ], dtype=np.uint8)
    path = tmp_path / "precision.gguf"
    writer = gguf.GGUFWriter(path, "flux")
    writer.add_tensor("projection.weight", blocks, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    for mode in ("memory", "eager"):
        models = []
        for precision in (torch.float32, torch.bfloat16):
            state, _ = load_gguf_state_dict(
                path, residency_mode=mode, decoded_dtype=torch.float32,
                dequant_dtype=precision,
            )
            model = GGUFOps.Linear(32, 1, bias=False, dtype=torch.float32)
            model.load_state_dict({"weight": state["projection.weight"].to("cpu", copy=True).clone()})
            models.append(model)
        inputs = torch.zeros(1, 32)
        inputs[0, 0] = 1
        torch.testing.assert_close(models[0](inputs), torch.tensor([[31.12109375]]), rtol=0, atol=0)
        torch.testing.assert_close(models[1](inputs), torch.tensor([[31.0]]), rtol=0, atol=0)


@pytest.mark.parametrize("precision,expected", [(torch.float32, 31.12109375), (torch.bfloat16, 31.0)])
def test_gguf_lora_precision_survives_resident_and_offloaded_execution(tmp_path, precision, expected):
    blocks = np.array([list(struct.pack("<e", 1.0)) + [0] * 32], dtype=np.uint8)
    path = tmp_path / "lora.gguf"
    writer = gguf.GGUFWriter(path, "flux")
    writer.add_tensor("projection.weight", blocks, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    state, info = load_gguf_state_dict(path)
    linear = GGUFOps.Linear(32, 1, bias=False, dtype=torch.float32)
    linear.load_state_dict({"weight": state["projection.weight"]})
    model = torch.nn.Sequential(linear)
    patcher = ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    patcher.attachments["gguf"] = info
    patcher.model_options["gguf_patch_options"] = {
        "keys": frozenset({"0.weight"}), "dtype": precision,
        "weight_dtype": torch.float32, "patch_on_device": True,
    }
    down = torch.zeros(1, 32)
    down[0, 0] = 31
    adapter = LoRAAdapter(set(), (torch.tensor([[1.00390625]]), down, None, None, None, None))
    patcher.add_patches({"0.weight": adapter})
    inputs = torch.zeros(1, 32)
    inputs[0, 0] = 1
    for target in (1024 * 1024, 1):
        patcher.patch_model(torch.device("cpu"), lowvram_model_memory=target)
        torch.testing.assert_close(model(inputs), torch.tensor([[expected]]), rtol=0, atol=0)
        if target > 1:
            patcher.partially_unload(torch.device("cpu"), 1)
            torch.testing.assert_close(model(inputs), torch.tensor([[expected]]), rtol=0, atol=0)
        patcher.unpatch_model(torch.device("cpu"))
        torch.testing.assert_close(model(inputs), torch.zeros(1, 1), rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["memory", "balanced", "eager"])
def test_native_loader_preserves_patch_precision_after_checkpoint_key_conversion(tmp_path, mode):
    from dinkster_inference.sd import load_diffusion_model

    path = tmp_path / "hunyuan.gguf"
    writer = gguf.GGUFWriter(path, "hunyuan-video")
    writer.add_tensor("img_in.proj.weight", np.zeros((128, 16, 1, 2, 2), dtype=np.float32))
    writer.add_tensor("final_layer.linear.weight", np.zeros((64, 128), dtype=np.float32))
    writer.add_tensor("txt_in.input_embedder.weight", np.zeros((128, 32), dtype=np.float32))
    writer.add_tensor("txt_in.individual_token_refiner.blocks.0.norm1.weight", np.ones(128, dtype=np.float32))
    block = np.array(list(struct.pack("<e", 1.0)) + [0] * 32, dtype=np.uint8)
    writer.add_tensor(
        "txt_in.t_embedder.mlp.0.weight", np.tile(block, (128, 8)),
        raw_dtype=gguf.GGMLQuantizationType.Q8_0,
    )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    patcher = load_diffusion_model(str(path), model_options={
        "dtype": torch.float32, "gguf_patch_dtype": torch.bfloat16,
        "gguf_residency": mode, "gguf_decoded_budget_bytes": 128 * 256 * 4,
    })
    key = "diffusion_model.txt_in.t_embedder.in_layer.weight"
    down = torch.zeros(1, 256)
    down[0, 0] = 31
    adapter = LoRAAdapter(set(), (torch.full((128, 1), 1.00390625), down, None, None, None, None))
    patcher.add_patches({key: adapter})
    patched = patcher.patch_weight_to_device(key, device_to=torch.device("cpu"), return_weight=True)
    inputs = torch.zeros(1, 256)
    inputs[0, 0] = 1
    torch.testing.assert_close(
        torch.nn.functional.linear(inputs, patched), torch.full((1, 128), 31.0),
        rtol=0, atol=0,
    )


@pytest.mark.parametrize("architecture", ["t5", "t5encoder"])
def test_standard_t5_gguf_keeps_bundled_tokenizer_and_embedding_values(tmp_path, architecture):
    from dinkster_inference.gguf import decode_gguf_tensor

    path = tmp_path / "t5.gguf"
    values = np.arange(-32, 32, dtype=np.int8).reshape(2, 32)
    blocks = np.array([
        list(struct.pack("<e", scale)) + list(row.view(np.uint8))
        for scale, row in zip((0.5, -1.25), values)
    ], dtype=np.uint8)
    writer = gguf.GGUFWriter(path, architecture)
    writer.add_tensor("token_embd.weight", blocks, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    state, _ = load_gguf_state_dict(path, text_model=True)
    assert "spiece_model" not in state
    torch.testing.assert_close(
        decode_gguf_tensor(state["shared.weight"]),
        torch.tensor(values.astype(np.float32) * np.array([0.5, -1.25])[:, None], dtype=torch.float32),
        rtol=0, atol=0,
    )


def test_mixed_gguf_stays_packed_and_matches_reference_operations(tmp_path):
    from dinkster_inference.gguf import GGUFWeightTensor, decode_gguf_tensor

    path = tmp_path / "mixed.gguf"
    writer = gguf.GGUFWriter(path, "flux")
    rng = np.random.default_rng(2374)
    references = {}
    # Independent GGML geometry, not taken from the decoder under test.
    for name, elements, size, scale_offsets in (
        ("Q4_0", 32, 18, (0,)),
        ("Q5_0", 32, 22, (0,)),
        ("Q8_0", 32, 34, (0,)),
        ("Q2_K", 256, 84, (80, 82)),
        ("Q3_K", 256, 110, (108,)),
        ("Q4_K", 256, 144, (0, 2)),
        ("Q5_K", 256, 176, (0, 2)),
        ("Q6_K", 256, 210, (208,)),
        ("IQ4_XS", 256, 136, (0,)),
    ):
        blocks = rng.integers(0, 256, size=(3, size), dtype=np.uint8)
        for offset in scale_offsets:
            blocks[:, offset:offset + 2] = np.array([0.125, -0.375, 0.75], dtype="<f2").view(np.uint8).reshape(3, 2)
        qtype = gguf.GGMLQuantizationType[name]
        writer.add_tensor(name + ".weight", blocks, raw_dtype=qtype)
        references[name] = torch.from_numpy(gguf.quants.dequantize(blocks, qtype).copy()).reshape(3, elements)
    writer.add_tensor("ordinary.weight", np.array([[1.25, -2.5]], dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    state, _ = load_gguf_state_dict(path, dequant_dtype=torch.float32)
    torch.testing.assert_close(state["ordinary.weight"], torch.tensor([[1.25, -2.5]]))
    for name, expected in references.items():
        weight = state[name + ".weight"]
        assert isinstance(weight, GGUFWeightTensor)
        packed = weight.as_subclass(torch.Tensor).clone()
        torch.testing.assert_close(decode_gguf_tensor(weight), expected, rtol=0, atol=0)
        linear = GGUFOps.Linear(expected.shape[1], 3, bias=False, dtype=torch.float32)
        embedding = GGUFOps.Embedding(3, expected.shape[1], dtype=torch.float32)
        linear.load_state_dict({"weight": weight})
        embedding.load_state_dict({"weight": weight})
        inputs = torch.linspace(-1.25, 0.75, 2 * expected.shape[1]).reshape(2, -1)
        tokens = torch.tensor([[2, 0, 2, 1]])
        torch.testing.assert_close(linear(inputs), torch.nn.functional.linear(inputs, expected), rtol=0, atol=0)
        torch.testing.assert_close(embedding(tokens, out_dtype=torch.float32), expected[tokens], rtol=0, atol=0)
        torch.testing.assert_close(weight.as_subclass(torch.Tensor), packed, rtol=0, atol=0)


def test_qwen_gguf_maps_decoder_weights_without_expansion(tmp_path):
    from dinkster_inference.gguf import GGUFWeightTensor, decode_gguf_tensor

    names = {
        "token_embd.weight": "model.embed_tokens.weight",
        "output.weight": "lm_head.weight",
        "output_norm.weight": "model.norm.weight",
        "blk.13.attn_norm.weight": "model.layers.13.input_layernorm.weight",
        "blk.13.attn_q_norm.weight": "model.layers.13.self_attn.q_norm.weight",
        "blk.13.attn_k_norm.weight": "model.layers.13.self_attn.k_norm.weight",
        "blk.13.attn_q.weight": "model.layers.13.self_attn.q_proj.weight",
        "blk.13.attn_k.weight": "model.layers.13.self_attn.k_proj.weight",
        "blk.13.attn_v.weight": "model.layers.13.self_attn.v_proj.weight",
        "blk.13.attn_output.weight": "model.layers.13.self_attn.o_proj.weight",
        "blk.13.ffn_norm.weight": "model.layers.13.post_attention_layernorm.weight",
        "blk.13.ffn_gate.weight": "model.layers.13.mlp.gate_proj.weight",
        "blk.13.ffn_up.weight": "model.layers.13.mlp.up_proj.weight",
        "blk.13.ffn_down.weight": "model.layers.13.mlp.down_proj.weight",
    }
    path = tmp_path / "qwen.gguf"
    writer = gguf.GGUFWriter(path, "qwen3")
    writer.add_uint32("qwen3.block_count", 14)
    writer.add_uint64("general.quantization_version", 2**32 + 7)
    writer.add_float64("test.precision", 1.0000000001)
    references = {}
    for index, (source, target) in enumerate(names.items()):
        if "norm" in source:
            values = np.arange(32, dtype=np.float32) * (index + 1)
            writer.add_tensor(source, values)
            references[target] = torch.from_numpy(values)
        else:
            blocks = np.arange(66, dtype=np.uint8).reshape(3, 22) + index
            blocks[:, :2] = np.array([0.5, -0.25, 0.125], dtype="<f2").view(np.uint8).reshape(3, 2)
            writer.add_tensor(source, blocks, raw_dtype=gguf.GGMLQuantizationType.Q5_0)
            references[target] = torch.from_numpy(gguf.quants.dequantize(blocks, gguf.GGMLQuantizationType.Q5_0).copy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    state, info = load_gguf_state_dict(path, text_model=True)
    assert set(state) == set(references)
    assert info.metadata["qwen3.block_count"] == 14
    assert info.metadata["general.quantization_version"] == 2**32 + 7
    assert info.metadata["test.precision"] == 1.0000000001
    for key, expected in references.items():
        if expected.ndim == 2:
            assert isinstance(state[key], GGUFWeightTensor) and state[key].dtype == torch.uint8
        torch.testing.assert_close(decode_gguf_tensor(state[key]), expected, rtol=0, atol=0)


def test_qwen_q5_gguf_public_loader_and_generation(tmp_path):
    from dinkster_inference.sd import load_clip
    from dinkster_inference.text_encoders.flux import Qwen3_8BModel

    # Keep the real 8B detection width, with one narrow attention/MLP layer.
    config = {"vocab_size": 32, "hidden_size": 4096, "intermediate_size": 32,
              "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1}
    structure = Qwen3_8BModel(device="meta", dtype=torch.float32, model_options={
        "model_name": "qwen3_8b", "qwen3_8b_model_config": config,
    })
    names = {
        "model.embed_tokens": "token_embd", "model.lm_head": "output", "model.norm": "output_norm",
        "model.layers.0.input_layernorm": "blk.0.attn_norm",
        "model.layers.0.post_attention_layernorm": "blk.0.ffn_norm",
        "model.layers.0.self_attn.q_norm": "blk.0.attn_q_norm",
        "model.layers.0.self_attn.k_norm": "blk.0.attn_k_norm",
        "model.layers.0.self_attn.q_proj": "blk.0.attn_q",
        "model.layers.0.self_attn.k_proj": "blk.0.attn_k",
        "model.layers.0.self_attn.v_proj": "blk.0.attn_v",
        "model.layers.0.self_attn.o_proj": "blk.0.attn_output",
        "model.layers.0.mlp.gate_proj": "blk.0.ffn_gate",
        "model.layers.0.mlp.up_proj": "blk.0.ffn_up",
        "model.layers.0.mlp.down_proj": "blk.0.ffn_down",
    }
    path = tmp_path / "qwen.gguf"
    writer = gguf.GGUFWriter(path, "qwen3")
    rng = np.random.default_rng(73)
    for key, tensor in structure.transformer.state_dict().items():
        name = names[key.removesuffix(".weight")] + ".weight"
        if tensor.ndim == 1:
            writer.add_tensor(name, np.ones(tuple(tensor.shape), np.float32))
        else:
            values = rng.normal(0, 0.02, tuple(tensor.shape)).astype(np.float32)
            writer.add_tensor(name, gguf.quants.quantize(values, gguf.GGMLQuantizationType.Q5_0),
                              raw_dtype=gguf.GGMLQuantizationType.Q5_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    clip = load_clip([str(path)], model_options={"dtype": torch.float32,
                                                "qwen3_8b_model_config": config})
    assert not clip.patcher.is_dynamic()
    tokens = {"qwen3_8b": [[(1, 1.0), (7, 1.0), (2, 1.0)]]}
    model = clip.cond_stage_model.qwen3_8b.transformer
    with torch.no_grad():
        hidden, _ = model.model(torch.tensor([[1, 7, 2]]), dtype=torch.float32)
        logits = model.logits(hidden)
        assert torch.isfinite(logits).all()
        expected = int(logits[0, -1].argmax())
        assert clip.generate(tokens, do_sample=False, max_length=1) == [expected]
    chat = clip.tokenize("What is the capital of France?")["qwen3_8b"][0]
    assert [token[0] for token in chat[:3]] == [151644, 872, 198]
