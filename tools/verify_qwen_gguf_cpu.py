"""Verify a complete local Qwen3 GGUF using existing model and tokenizer paths."""

import argparse
import json
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--reference-prefix", type=Path,
                        help="Prefix of independent -logits.f32 and .json outputs")
    options = parser.parse_args()
    from dinkster_inference.cli_args import args
    args.cpu = True
    from dinkster_inference.gguf import GGUFWeightTensor, load_gguf_state_dict
    from dinkster_inference.gguf_ops import GGUFOps
    from dinkster_inference.text_encoders.flux import KleinTokenizer8B, Qwen3_8BModel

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
    model = Qwen3_8BModel(dtype=torch.float32, model_options={
        "custom_operations": GGUFOps, "model_name": "qwen3_8b",
        "qwen3_8b_model_config": config,
    }).eval()
    state["model.lm_head.weight"] = state.pop("lm_head.weight")
    model.transformer.load_state_dict(state, strict=True)
    packed_count = sum(isinstance(value, GGUFWeightTensor) for value in state.values())
    del state
    tokenizer = KleinTokenizer8B()
    prompt = "What is the capital of France?"
    tokens = tokenizer.tokenize_with_weights(prompt)
    padded = [token[0] for token in tokens["qwen3_8b"][0]]
    model.execution_device = torch.device("cpu")
    with torch.inference_mode():
        _, mask, counts, _ = model.process_tokens([padded], model.execution_device)
        inputs = torch.tensor([padded], dtype=torch.long)[:, mask[0].bool()]
        ids = inputs[0].tolist()
        assert counts == [len(ids)]
        assert mask.tolist() == [[1] * len(ids) + [0] * (len(padded) - len(ids))]
        hidden, _ = model.transformer.model(inputs, dtype=torch.float32)
        logits = model.transformer.logits(hidden)
        assert torch.isfinite(logits).all()
        direct_token = int(logits[0, -1].argmax())
        first_generation_logits = []

        def capture_first_logits(module, inputs, output):
            if not first_generation_logits:
                first_generation_logits.append(output.detach().clone())

        handle = model.transformer.model.lm_head.register_forward_hook(capture_first_logits)
        try:
            generated = model.generate(tokens, do_sample=False, max_length=3, temperature=1.0,
                                       top_k=50, top_p=0.95, min_p=0.0, repetition_penalty=1.0, seed=42)
        finally:
            handle.remove()
        torch.testing.assert_close(first_generation_logits[0], logits, rtol=0, atol=0)
    assert generated[0] == direct_token, (generated, direct_token)
    reference_report = None
    if options.reference_prefix is not None:
        import numpy as np
        prefix = str(options.reference_prefix)
        reference = json.loads(Path(prefix + ".json").read_text())
        assert reference["prompt_ids"] == ids
        assert reference["generated_ids"] == generated
        reference_logits = torch.from_numpy(np.fromfile(prefix + "-logits.f32", dtype=np.float32))
        assert reference_logits.shape == logits[0, -1].shape
        assert torch.isfinite(reference_logits).all()
        difference = logits[0, -1] - reference_logits
        reference_report = {"ids_and_greedy_match": True,
                            "logit_max_abs": float(difference.abs().max()),
                            "logit_rmse": float(difference.square().mean().sqrt())}
    sys.stdout.write(json.dumps({"checkpoint": options.checkpoint, "packed_tensors": packed_count,
        "prompt_ids": ids, "logits_shape": list(logits.shape), "finite_logits": True,
        "padding_count": len(padded) - len(ids), "generated_ids": generated,
        "decoded": tokenizer.qwen3_8b.tokenizer.decode(generated),
        "first_logits_padding_invariant_exact": True,
        "first_token_matches_direct_forward": True, "reference": reference_report}) + "\n")


if __name__ == "__main__":
    main()
