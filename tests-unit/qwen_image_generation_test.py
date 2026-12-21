import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.text_encoders.qwen_image_generation import QwenImageTokenizer, te


def test_qwen_image_media_and_default_generation():
    tokenizer = QwenImageTokenizer()
    images = [torch.full((1, 28, 56, 3), value) for value in (0.2, 0.8)]
    batch = torch.cat(images)
    individual = torch.full((1, 56, 28, 3), 0.5)
    for kwargs, expected in (
        ({"image": images[0]}, images[:1]),
        ({"image": batch}, images),
        ({"image": batch, "images": []}, images),
        ({"images": images}, images),
        ({"images": images, "image": torch.zeros_like(batch)}, images),
        ({"images": [batch, individual]}, [*images, individual]),
        ({"images": [individual, batch], "image": torch.zeros_like(batch)},
         [individual, *images]),
    ):
        tokens = tokenizer.tokenize_with_weights("Describe each image.", **kwargs)
        media = [token[0]["data"] for row in tokens["qwen25_7b"]
                 for token in row if isinstance(token[0], dict)]
        assert len(media) == len(expected)
        for actual, wanted in zip(media, expected):
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)

    plain = tokenizer.tokenize_with_weights("Describe each image.")
    assert not any(isinstance(token[0], dict) for row in plain["qwen25_7b"] for token in row)
    template = "<|vision_start|><|image_pad|><|vision_end|>{}"
    two_slots = template.replace("{}", "") + template
    for prompt, custom_template, kwargs, supplied, bound in (
        ("Describe.", template, {"images": images}, 2, 1),
        ("Describe.", "{}", {"image": batch}, 2, 0),
        ("Describe.", two_slots, {"images": [batch, individual]}, 3, 2),
        ("<|im_start|>user\nDescribe.", two_slots, {"images": images}, 2, 0),
        ("<|start_header_id|>user\nDescribe.", two_slots, {"images": images}, 2, 0),
    ):
        with pytest.raises(ValueError, match=rf"binds {bound} image slots for {supplied} supplied frames"):
            tokenizer.tokenize_with_weights(prompt, llama_template=custom_template, **kwargs)
    custom = tokenizer.tokenize_with_weights(
        "Describe.", images=[individual, images[0]], llama_template=two_slots,
        return_word_ids=True)
    media = [token[0]["data"] for row in custom["qwen25_7b"]
             for token in row if isinstance(token[0], dict)]
    assert len(media) == 2
    for actual, wanted in zip(media, [individual, images[0]]):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    raw = tokenizer.tokenize_with_weights(
        "<|im_start|>user\n" + two_slots.format("Describe."), images=images,
        llama_template="ignored {}")
    media = [token[0]["data"] for row in raw["qwen25_7b"]
             for token in row if isinstance(token[0], dict)]
    assert len(media) == 2
    for actual, wanted in zip(media, images):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)

    # Only the small language fixture needs storage; this case does not run vision.
    model = te(lm_head=True)(device="meta", dtype=torch.float32, model_options={
        "qwen25_7b_model_config": {
            "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 1,
            "num_attention_heads": 1, "num_key_value_heads": 1,
        },
    })
    language = model.qwen25_7b.transformer.model.to_empty(device="cpu")
    with torch.no_grad():
        for parameter in language.parameters():
            parameter.zero_()
        language.norm.weight.fill_(1)
        language.embed_tokens.weight[5].fill_(0.5)
        language.embed_tokens.weight[6].fill_(2)
        language.lm_head.weight[151645].fill_(1)
    model.set_clip_options({"execution_device": torch.device("cpu")})
    with torch.inference_mode():
        generated = model.generate({"qwen25_7b": [[(5, 1.0)]]},
                                   do_sample=False, max_length=3, seed=42)
    assert generated == [151645]
