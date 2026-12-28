"""Verify a complete local Qwen3 GGUF using existing model and tokenizer paths."""

import argparse
import json
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    options = parser.parse_args()
    from dinkster_inference.cli_args import args
    args.cpu = True
    from dinkster_inference.gguf import GGUFWeightTensor, load_gguf_state_dict
    from dinkster_inference.gguf_ops import GGUFOps
    from dinkster_inference.text_encoders.llama import Qwen3_8B
    from dinkster_inference.text_encoders.tokenizer import Qwen2Tokenizer

    torch.set_num_threads(4)
    state, info = load_gguf_state_dict(options.checkpoint, text_model=True, dequant_dtype=torch.float32)
    config = {"vocab_size": state["model.embed_tokens.weight"].shape[0]}
    for target, source in {
        "hidden_size": "embedding_length", "intermediate_size": "feed_forward_length",
        "num_hidden_layers": "block_count", "num_attention_heads": "attention.head_count",
        "num_key_value_heads": "attention.head_count_kv", "max_position_embeddings": "context_length",
        "rms_norm_eps": "attention.layer_norm_rms_epsilon", "rope_theta": "rope.freq_base",
    }.items():
        config[target] = info.metadata["qwen3." + source]
    model = Qwen3_8B(config, torch.float32, "cpu", GGUFOps).eval()
    state["model.lm_head.weight"] = state.pop("lm_head.weight")
    model.load_state_dict(state, strict=True)
    packed_count = sum(isinstance(value, GGUFWeightTensor) for value in state.values())
    del state
    tokenizer_path = Path(__file__).resolve().parents[1] / "dinkster_inference/text_encoders/qwen25_tokenizer"
    tokenizer = Qwen2Tokenizer.from_pretrained(str(tokenizer_path))
    prompt = "The capital of France is"
    ids = tokenizer.encode(prompt)
    assert tokenizer.decode(ids) == prompt
    inputs = torch.tensor([ids], dtype=torch.long)
    with torch.inference_mode():
        hidden, _ = model.model(inputs, dtype=torch.float32)
        logits = model.logits(hidden)
        assert torch.isfinite(logits).all()
        direct_token = int(logits[0, -1].argmax())
        embeds = model.model.embed_tokens(inputs, out_dtype=torch.float32)
        generated = model.generate(embeds=embeds, do_sample=False, max_length=2, execution_dtype=torch.float32)
    assert generated[0] == direct_token, (generated, direct_token)
    sys.stdout.write(json.dumps({"checkpoint": options.checkpoint, "packed_tensors": packed_count,
        "prompt_ids": ids, "logits_shape": list(logits.shape), "finite_logits": True,
        "generated_ids": generated, "decoded": tokenizer.decode(generated),
        "first_token_matches_direct_forward": True}) + "\n")


if __name__ == "__main__":
    main()
