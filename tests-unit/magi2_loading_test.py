import json
import sys
import types

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import model_base, sd, supported_models


def test_packed_wrapper_preserves_inputs_and_requires_scoped_source(monkeypatch):
    class Transformer(torch.nn.Module):
        def __init__(self, *, device, dtype, operations):
            super().__init__()
            self.dtype = dtype
            self.weight = torch.nn.Parameter(torch.empty(1, device=device, dtype=torch.float32))

        def forward(self, x, text, coords, modality, time_features, *, source, transformer_options):
            assert x.dtype == text.dtype == coords.dtype == time_features.dtype == torch.float32
            assert modality.dtype == torch.int64
            assert source is transformer_options["magi2_source"]
            return x + time_features

    module = types.ModuleType("dinkster_inference.ldm.magi2.model")
    module.Magi2Transformer = Transformer
    monkeypatch.setitem(sys.modules, module.__name__, module)
    config = supported_models.MAGI2({"image_model": "magi2"})
    config.set_inference_dtype(torch.bfloat16, None)
    model = config.get_model({}, device=torch.device("cpu"))
    assert isinstance(model, model_base.MAGI2)
    x = torch.tensor([[1.00390625, -2.5]])
    features = torch.tensor([[0.125, 7.0]])
    inputs = dict(c_crossattn=x, coords=x, modality=torch.tensor([0]), time_features=features)
    with pytest.raises(ValueError, match="per-call"):
        model.apply_model(x, torch.tensor([0.2]), **inputs)
    with pytest.raises(ValueError, match="time_features"):
        model.apply_model(x, None, transformer_options={"magi2_source": object()})
    options = {"magi2_source": object()}
    actual = model.apply_model(x, torch.tensor([0.2]), transformer_options=options, **inputs)
    torch.testing.assert_close(actual, x + features, rtol=0, atol=0)


@pytest.mark.parametrize("invalid", [None, "missing_dense", "missing_bank", "bank_shape", "precision"])
def test_ordinary_loader_validates_before_reading_and_keeps_dense_precision(tmp_path, monkeypatch, invalid):
    # Contract doubles keep this public-loader test independent of model width and codecs.
    class Transformer(torch.nn.Module):
        def __init__(self, *, device, dtype, operations):
            super().__init__()
            self.dtype = dtype
            self.adapter = torch.nn.Parameter(torch.empty(2, device=device, dtype=torch.float32))
            self.projection = torch.nn.Parameter(torch.empty(1, device=device, dtype=dtype))

    tensors = {
        "adapter": {"shape": [2], "dtype": "F32", "encoding": "raw"},
        "projection": {"shape": [1], "dtype": "BF16", "encoding": "raw"},
    }
    for layer in range(2, 38):
        for name, shape in (("W_gate_up", [4096, 4096, 512]), ("W_down", [4096, 512, 2048])):
            tensors[f"block.layers.{layer}.mlp.moe_mlp.{name}"] = {
                "shape": shape, "dtype": "BF16", "encoding": "int8-row",
            }
    if invalid == "missing_dense":
        tensors.pop("projection")
    elif invalid == "missing_bank":
        tensors.pop("block.layers.37.mlp.moe_mlp.W_down")
    elif invalid == "bank_shape":
        tensors["block.layers.2.mlp.moe_mlp.W_down"]["shape"] = [4096, 2048, 512]
    elif invalid == "precision":
        tensors["adapter"]["dtype"] = "BF16"
    path = tmp_path / "magi2-packed.json"
    path.write_text(json.dumps({"format": "magi2-packed-v1", "tensors": tensors}))

    class Reader:
        def __init__(self, path):
            self.manifest = json.loads(path.read_text())

        def iter_raw_parts(self, key):
            if invalid:
                pytest.fail("Invalid checkpoint reached tensor allocation")
            if key == "adapter":
                yield 0, 1, torch.tensor([1.00390625], dtype=torch.float32)
                yield 1, 2, torch.tensor([-3.125], dtype=torch.float32)
            elif key == "projection":
                yield 0, 1, torch.tensor([2.5], dtype=torch.bfloat16)
            else:
                pytest.fail("Loader attempted to expand an expert bank")

    for name, symbol, value in (
        ("dinkster_inference.ldm.magi2.model", "Magi2Transformer", Transformer),
        ("dinkster_inference.magi2_packed", "PackedCheckpoint", Reader),
    ):
        module = types.ModuleType(name)
        setattr(module, symbol, value)
        monkeypatch.setitem(sys.modules, name, module)
    if invalid:
        with pytest.raises(ValueError, match="MAGI-2"):
            sd.load_diffusion_model(path, disable_dynamic=True)
        return
    patcher = sd.load_diffusion_model(path, disable_dynamic=True)
    weights = patcher.model.diffusion_model.state_dict()
    torch.testing.assert_close(weights["adapter"], torch.tensor([1.00390625, -3.125]), rtol=0, atol=0)
    assert weights["projection"].dtype == torch.bfloat16
    assert set(weights) == {"adapter", "projection"}
