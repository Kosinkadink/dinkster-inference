"""Ordinary encoding preserves pooled and intermediate results across CLIP ranges."""

import copy
from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import memory_reservations, model_management, sd, sd1_clip
from dinkster_inference.block_placement import PlacementRefused


@pytest.fixture
def clip():
    torch.set_num_threads(1)
    config = {
        "num_hidden_layers": 3, "hidden_size": 8, "num_attention_heads": 2,
        "intermediate_size": 13, "hidden_act": "gelu", "max_position_embeddings": 6,
        "eos_token_id": 2,
    }
    target = SimpleNamespace(
        clip=sd1_clip.SD1ClipModel,
        tokenizer=lambda **kwargs: SimpleNamespace(state_dict=lambda: {}),
        params={"clip_model": sd1_clip.SDClipModel, "textmodel_json_config": config, "max_length": 6,
                "special_tokens": {"start": 1, "end": 2, "pad": 0}, "freeze": False},
    )
    value = sd.CLIP(target, model_options={"dtype": torch.float32}, disable_dynamic=True)
    generator = torch.Generator().manual_seed(37)
    with torch.no_grad():
        for parameter in value.cond_stage_model.parameters():
            parameter.copy_(torch.rand(parameter.shape, generator=generator) * 0.4 - 0.2)
    yield value
    model_management.unload_model_and_clones(value.patcher)


TOKENS = {"l": [[(1, 1.0), (7, 1.3), (19, 0.6), (2, 1.0), (0, 1.0), (0, 1.0)]]}


def test_ordinary_pipeline_matches_pooled_and_intermediate_encodings(clip):
    original = {name: value.clone() for name, value in clip.get_sd().items()}
    for layer in (None, -2, "all"):
        ordinary = clip.clone()
        if layer == "all":
            ordinary.cond_stage_model.clip_l.layer = "all"
            ordinary.cond_stage_model.clip_l.options_default = ("all", None, True)
        else:
            ordinary.clip_layer(layer)
        with torch.inference_mode():
            expected = ordinary.encode_from_tokens(TOKENS, return_dict=True)
        for counts in ([1, 2], [2, 1], [3], None):
            devices = [torch.device("cpu", rank) for rank in range(len(counts) if counts is not None else 2)]
            placed = ordinary.with_execution_preferences(strategy="require:pp", devices=devices, counts=counts)
            # The immutable request survives clones; caller-owned lists do not.
            sibling = placed.clone()
            devices.clear()
            if counts is not None:
                counts.clear()
            with torch.inference_mode():
                actual = sibling.encode_from_tokens(TOKENS, return_dict=True)
                scheduled = sibling.encode_from_tokens_scheduled(TOKENS, add_dict={"tag": 41})
            torch.testing.assert_close(actual["cond"], expected["cond"], rtol=0, atol=0)
            torch.testing.assert_close(actual["pooled_output"], expected["pooled_output"], rtol=0, atol=0)
            torch.testing.assert_close(scheduled[0][0], expected["cond"], rtol=0, atol=0)
            assert scheduled[0][1]["tag"] == 41
    assert getattr(clip, "_clip_execution", None) is None
    for name, value in clip.patcher.model.state_dict().items():
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)
    assert all(value.device.type == "cpu" for value in clip.patcher.model.parameters())
    assert not torch.cuda.is_initialized()


def test_require_refuses_and_prefer_explains_without_changing_siblings(clip, caplog):
    with torch.inference_mode():
        expected = clip.encode_from_tokens(TOKENS)
    with pytest.raises(PlacementRefused, match="tensor parallel needs"):
        clip.with_execution_preferences(strategy="require:tp")
    with pytest.raises(PlacementRefused, match="exactly 2"):
        clip.with_execution_preferences(strategy="exact:2:pp", devices=["cpu:0"], counts=[3])
    fallback = clip.with_execution_preferences(strategy="tp")
    assert "tensor parallel needs" in caplog.text
    # An unsupported execution path must refuse before it changes or runs weights.
    routed = clip.with_execution_preferences(strategy="require:pp", devices=["cpu:0", "cpu:1"], counts=[1, 2])
    routed.patcher.add_object_patch("clip_l.logit_scale", torch.nn.Parameter(torch.tensor(0.3)))
    with pytest.raises(PlacementRefused, match="object patches"):
        routed.encode_from_tokens(TOKENS)
    fallback = routed.with_execution_preferences(strategy="pp", devices=["cpu:0", "cpu:1"], counts=[1, 2])
    with torch.inference_mode():
        torch.testing.assert_close(fallback.encode_from_tokens(TOKENS), expected)
        torch.testing.assert_close(clip.encode_from_tokens(TOKENS), expected)
    assert "object patches" in caplog.text
    caplog.clear()
    with torch.inference_mode():
        torch.testing.assert_close(clip.encode_from_tokens(TOKENS), expected)
    assert not caplog.text
    assert getattr(clip, "_clip_execution", None) is None
    assert memory_reservations.current() is None


def test_encoding_uses_retargeted_patcher_and_recovers_after_failure(clip, monkeypatch):
    other = clip.clone()
    target = SimpleNamespace(**clip.__dict__)
    # A retargeted patcher may have a freshly recreated model, unlike its source.
    target.cond_stage_model = copy.deepcopy(clip.patcher.model)
    with torch.no_grad():
        target.cond_stage_model.clip_l.transformer.text_projection.weight.mul_(2)
    other.patcher = clip.patcher.clone(model_override=(target.cond_stage_model, ({}, {}, {}, set())))
    with torch.inference_mode():
        expected = other.clone()
        expected.cond_stage_model = other.patcher.model
        expected = expected.encode_from_tokens(TOKENS, return_pooled=True)
        actual = other.encode_from_tokens(TOKENS, return_pooled=True)
        source = clip.encode_from_tokens(TOKENS, return_pooled=True)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    assert not torch.equal(actual[1], source[1])
    placed = clip.with_execution_preferences(strategy="require:pp", devices=["cpu:0", "cpu:1"], counts=[2, 1])
    original = sd1_clip.SD1ClipModel.encode_token_weights
    def fail(self, tokens):
        raise RuntimeError("encoding interrupted")
    with monkeypatch.context() as patch:
        patch.setattr(sd1_clip.SD1ClipModel, "encode_token_weights", fail)
        with pytest.raises(RuntimeError, match="encoding interrupted"):
            placed.encode_from_tokens(TOKENS)
    assert sd1_clip.SD1ClipModel.encode_token_weights is original
    with torch.inference_mode():
        torch.testing.assert_close(placed.encode_from_tokens(TOKENS), clip.encode_from_tokens(TOKENS), rtol=0, atol=0)
    assert not torch.cuda.is_initialized()
