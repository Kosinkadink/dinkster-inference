import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.text_encoders.flux import KleinTokenizer8B, Qwen3_8BModel, Qwen3Tokenizer8B


def test_qwen_generation_ignores_left_and_right_padding():
    model = Qwen3_8BModel(dtype=torch.float32, model_options={
        "model_name": "qwen3_8b",
        "qwen3_8b_model_config": {
            "vocab_size": 32, "hidden_size": 128, "intermediate_size": 192,
            "num_hidden_layers": 1, "num_attention_heads": 1,
            "num_key_value_heads": 1,
        },
    })
    model.special_tokens = {"pad": 0}
    model.execution_device = torch.device("cpu")
    generator = torch.Generator().manual_seed(19)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight"):
                parameter.fill_(1)
            else:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.2)
    options = dict(do_sample=False, max_length=3, temperature=1.0, top_k=50,
                   top_p=0.95, min_p=0.0, repetition_penalty=1.0, seed=42)
    with torch.inference_mode():
        for special_tokens, prompt in (({"pad": 0}, [3, 11, 7]),
                                       ({"pad": 0, "end": 31}, [3, 0, 11, 7, 31])):
            model.special_tokens = special_tokens
            embeds = model.transformer.get_input_embeddings()(torch.tensor([prompt]), out_dtype=torch.float32)
            expected = model.transformer.generate(embeds, **options)
            assert len(expected) == 3
            for ids in (prompt, [0, 0, *prompt], [*prompt, 0, 0, 0]):
                actual = model.generate({"qwen3_8b": [[(token, 1.0) for token in ids]]}, **options)
                assert actual == expected


def test_generation_rejects_no_valid_positions_but_accepts_empty_chat():
    model = Qwen3_8BModel(dtype=torch.float32, model_options={
        "model_name": "qwen3_8b", "qwen3_8b_model_config": {
            "vocab_size": 151669, "hidden_size": 128, "intermediate_size": 192,
            "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1,
        },
    })
    model.execution_device = torch.device("cpu")
    options = dict(do_sample=False, max_length=1, temperature=1.0, top_k=50,
                   top_p=0.95, min_p=0.0, repetition_penalty=1.0, seed=42)
    with torch.inference_mode():
        for tokens in ([], [[]], Qwen3Tokenizer8B().tokenize_with_weights("")):
            with pytest.raises(ValueError, match="at least one valid prompt token"):
                model.generate(tokens, **options)
        for parameter in model.parameters():
            parameter.zero_()
        assert model.generate(KleinTokenizer8B().tokenize_with_weights(""), **options) == [0]
