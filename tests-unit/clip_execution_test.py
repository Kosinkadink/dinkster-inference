"""Ordinary encoding keeps preferences local and refuses absent parallel adapters."""

import copy
from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import model_management, sd, sd1_clip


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


def test_prefer_falls_back_and_require_remains_local_to_clones(clip, caplog):
    with torch.inference_mode():
        expected = clip.encode_from_tokens(TOKENS, return_dict=True)
    for method, reason in (("pp", "concurrent pipeline"), ("layer_ranges", "separately composed placement adapter"), ("tp", "rank-local Q/K/V")):
        required = clip.with_execution_preferences(strategy="require:" + method, max_gpus=2)
        for request in (required, required.clone()):
            with pytest.raises(RuntimeError, match=reason):
                request.encode_from_tokens(TOKENS)
        preferred = required.with_execution_preferences(strategy=method, max_gpus=2)
        caplog.clear()
        with torch.inference_mode():
            actual = preferred.encode_from_tokens_scheduled(TOKENS, add_dict={"tag": 41})
        torch.testing.assert_close(actual[0][0], expected["cond"], rtol=0, atol=0)
        torch.testing.assert_close(actual[0][1]["pooled_output"], expected["pooled_output"], rtol=0, atol=0)
        assert actual[0][1]["tag"] == 41
        assert sum(reason in record.message for record in caplog.records) == 1
        for ordinary in (clip, clip.clone(), required.with_execution_preferences(strategy="auto")):
            caplog.clear()
            with torch.inference_mode():
                torch.testing.assert_close(ordinary.encode_from_tokens(TOKENS), expected["cond"], rtol=0, atol=0)
            assert not caplog.text
    for strategy in ("exact:2:pp", "exact:2:require:tp", "exact:2:auto"):
        exact = clip.with_execution_preferences(strategy=strategy, max_gpus=2)
        with pytest.raises(RuntimeError, match="refused"):
            exact.encode_from_tokens_scheduled(TOKENS)
    assert not torch.cuda.is_initialized()


def test_ordinary_encoding_uses_the_retargeted_patchers_model(clip):
    other = clip.clone()
    model = copy.deepcopy(clip.patcher.model)
    with torch.no_grad():
        model.clip_l.transformer.text_projection.weight.mul_(2)
    other.patcher = clip.patcher.clone(model_override=(model, ({}, {}, {}, set())))
    with torch.inference_mode():
        expected = other.clone()
        expected.cond_stage_model = model
        expected = expected.encode_from_tokens(TOKENS, return_pooled=True)
        actual = other.encode_from_tokens(TOKENS, return_pooled=True)
        source = clip.encode_from_tokens(TOKENS, return_pooled=True)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    assert not torch.equal(actual[1], source[1])
    assert clip.cond_stage_model is clip.patcher.model
    assert not torch.cuda.is_initialized()
