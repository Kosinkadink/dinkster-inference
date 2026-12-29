"""Ordinary encoding preserves pooled and intermediate results across CLIP ranges."""

import contextlib
import contextvars
import copy
from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import memory_reservations, model_management, sd, sd1_clip
from dinkster_inference.block_placement import PlacementRefused


@pytest.mark.parametrize("name", ["qwen3_4b", "qwen3_8b"])
def test_klein_raw_generation_preserves_default_and_explicit_templates(name):
    from dinkster_inference.text_encoders.flux import KleinTokenizer

    tokenizer = KleinTokenizer(name=name)
    raw = getattr(tokenizer, name)
    for text in ("", "A red kite beside seven trees"):
        expected = {name: raw.tokenize_with_weights(text, min_length=0, disable_weights=True)}
        assert tokenizer.tokenize_with_weights(
            text, skip_template=True, min_length=0, system_prompt="Do not insert a system turn"
        ) == expected
        explicit = {name: raw.tokenize_with_weights("prefix " + text + " suffix", min_length=0, disable_weights=True)}
        assert tokenizer.tokenize_with_weights(
            text, skip_template=True, llama_template="prefix {} suffix", min_length=0
        ) == explicit
        default = {name: raw.tokenize_with_weights(tokenizer.llama_template.format(text), disable_weights=True)}
        assert tokenizer.tokenize_with_weights(text) == default
        assert tokenizer.tokenize_with_weights(text, skip_template=False) == default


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
    value = sd.CLIP(target, model_options={"dtype": torch.float32})
    generator = torch.Generator().manual_seed(37)
    with torch.no_grad():
        for parameter in value.cond_stage_model.parameters():
            parameter.copy_(torch.rand(parameter.shape, generator=generator) * 0.4 - 0.2)
    yield value
    model_management.unload_model_and_clones(value.patcher)


TOKENS = {"l": [[(1, 1.0), (7, 1.3), (19, 0.6), (2, 1.0), (0, 1.0), (0, 1.0)]]}


def test_ordinary_ranges_match_pooled_and_intermediate_encodings(clip):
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
            placed = ordinary.with_execution_preferences(strategy="require:layer_ranges", devices=devices, counts=counts)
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


@pytest.mark.parametrize("model_class", ["Qwen3_06B", "Qwen3_4B", "Qwen3_8B"])
def test_ordinary_qwen_ranges_preserve_weighted_encoding_masks_and_layer_taps(monkeypatch, model_class):
    from dinkster_inference.text_encoders import llama

    torch.set_num_threads(1)
    config = {
        "num_hidden_layers": 3, "hidden_size": 16, "num_attention_heads": 2,
        "num_key_value_heads": 1, "intermediate_size": 23,
        "vocab_size": 37, "max_position_embeddings": 32,
    }
    target = SimpleNamespace(
        clip=sd1_clip.SD1ClipModel,
        tokenizer=lambda **kwargs: SimpleNamespace(state_dict=lambda: {}),
        params={"clip_model": sd1_clip.SDClipModel, "model_class": getattr(llama, model_class),
                "textmodel_json_config": config, "max_length": 6,
                "special_tokens": {"pad": 0}, "freeze": False,
                "enable_attention_masks": True, "return_attention_masks": True},
    )
    value = sd.CLIP(target, model_options={"dtype": torch.float32})
    generator = torch.Generator().manual_seed(917)
    with torch.no_grad():
        for name, parameter in value.patcher.model.named_parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.04 + (1 if "norm" in name else 0))
    core = value.patcher.model.clip_l.transformer
    original = {name: parameter.clone() for name, parameter in core.state_dict().items()}
    plain = {"l": [[(3, 1.0), (11, 1.0), (5, 1.0), (0, 1.0)]]}
    weighted = {"l": [[(3, 1.0), (11, 1.3), (5, 0.6), (0, 1.0)]]}
    try:
        # This is a genuine ordinary CLIP consumer, not the generation API.
        for layer in (None, -2, [0, 2, 3], "all"):
            for normalized in (False, True):
                inner = value.patcher.model.clip_l
                inner.layer_norm_hidden_state = normalized
                if isinstance(layer, (list, str)):
                    inner.options_default = (layer, None, True)
                    value.clip_layer(None)
                else:
                    inner.options_default = ("last", None, True)
                    value.clip_layer(layer)
                tokens = weighted if layer is None or isinstance(layer, int) else plain
                with torch.inference_mode():
                    expected = value.encode_from_tokens(tokens, return_dict=True)
                for counts in ([1, 2], [2, 1], None):
                    devices = ["cpu:0", "cpu:1"]
                    request = value.with_execution_preferences(
                        strategy="exact:2:require:layer_ranges", devices=devices, counts=counts,
                    )
                    sibling = request.clone()
                    devices.clear()
                    assert request._clip_execution[:4] == ("layer_ranges", True, 2, None)
                    with torch.inference_mode():
                        actual = sibling.encode_from_tokens_scheduled(tokens)[0]
                    torch.testing.assert_close(actual[0], expected["cond"], rtol=0, atol=0)
                    torch.testing.assert_close(actual[1]["attention_mask"], expected["attention_mask"])
                    assert actual[1]["pooled_output"] is expected["pooled_output"] is None
        # Once the real forward begins, a failed request is never retried as Prefer.
        preferred = value.with_execution_preferences(strategy="layer_ranges", devices=["cpu:0", "cpu:1"], counts=[1, 2])
        with monkeypatch.context() as patch:
            def fail(*args, **kwargs):
                raise RuntimeError("Qwen encoding interrupted")
            patch.setattr(llama.TransformerBlock, "forward", fail)
            with pytest.raises(RuntimeError, match="Qwen encoding interrupted"):
                preferred.encode_from_tokens(plain)
        with torch.inference_mode():
            torch.testing.assert_close(preferred.encode_from_tokens(plain), value.encode_from_tokens(plain), rtol=0, atol=0)
        # A competing alias can own the actual layers without owning this
        # wrapper. Refusing its encoding must not first unload those layers.
        assert value.patcher in model_management.loaded_models()
        competitor = contextvars.Context()
        held = contextlib.ExitStack()
        try:
            competitor.run(held.enter_context, memory_reservations.exclusive([], places=list(core.model.modules())))
            with pytest.raises(memory_reservations.AdmissionRefused):
                preferred.encode_from_tokens(plain)
            assert value.patcher in model_management.loaded_models()
        finally:
            competitor.run(held.close)
        assert getattr(value, "_clip_execution", None) is None
        assert value.patcher.model.clip_l.transformer is core
        for name, parameter in core.state_dict().items():
            torch.testing.assert_close(parameter, original[name], rtol=0, atol=0)
        assert memory_reservations.current() is None
        assert not torch.cuda.is_initialized()
    finally:
        model_management.unload_model_and_clones(value.patcher)


def test_require_refuses_and_prefer_explains_without_changing_siblings(clip, caplog):
    with torch.inference_mode():
        expected = clip.encode_from_tokens(TOKENS)
    with pytest.raises(PlacementRefused, match="tensor parallel needs"):
        clip.with_execution_preferences(strategy="require:tp").encode_from_tokens(TOKENS)
    with pytest.raises(PlacementRefused, match="concurrent pipeline"):
        clip.with_execution_preferences(strategy="require:pp").encode_from_tokens(TOKENS)
    with pytest.raises(PlacementRefused, match="exactly 2"):
        clip.with_execution_preferences(strategy="exact:2:layer_ranges", devices=["cpu:0"], counts=[3]).encode_from_tokens(TOKENS)
    fallback = clip.with_execution_preferences(strategy="tp")
    with torch.inference_mode():
        torch.testing.assert_close(fallback.encode_from_tokens(TOKENS), expected)
    assert "tensor parallel needs" in caplog.text
    # An unsupported execution path must refuse before it changes or runs weights.
    routed = clip.with_execution_preferences(strategy="require:layer_ranges", devices=["cpu:0", "cpu:1"], counts=[1, 2])
    routed.patcher.add_object_patch("clip_l.logit_scale", torch.nn.Parameter(torch.tensor(0.3)))
    with pytest.raises(PlacementRefused, match="object patches"):
        routed.encode_from_tokens(TOKENS)
    fallback = routed.with_execution_preferences(strategy="layer_ranges", devices=["cpu:0", "cpu:1"], counts=[1, 2])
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
    placed = clip.with_execution_preferences(strategy="require:layer_ranges", devices=["cpu:0", "cpu:1"], counts=[2, 1])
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
