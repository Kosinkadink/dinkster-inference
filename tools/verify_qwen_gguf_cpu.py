"""Verify a complete local Qwen3 GGUF using existing model and tokenizer paths."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--reference-prefix", type=Path,
                        help="Prefix of independent -logits.f32 and .json outputs")
    options = parser.parse_args()
    from dinkster_inference.cli_args import args
    args.cpu = True
    from dinkster_inference import gguf, model_patcher, sd
    from dinkster_inference.gguf import GGUFWeightTensor

    assert torch.cuda.device_count() == 0 and not torch.cuda.is_available(), "CPU-only environment required"
    torch.set_num_threads(4)
    source = {}
    original = {}
    load = gguf.load_gguf_state_dict

    def observe_load(*args, **kwargs):
        state, info = load(*args, **kwargs)
        source.update(state)
        original.update(backing(state.values()))
        return state, info

    def backing(weights):
        return {value.data_ptr(): (value.untyped_storage()._cdata, tuple(value.shape), value.ggml_type.name,
                                  hashlib.sha256(value.as_subclass(torch.Tensor).numpy()).hexdigest())
                for value in weights if isinstance(value, GGUFWeightTensor)}

    with patch.object(gguf, "load_gguf_state_dict", side_effect=observe_load), patch.object(
        model_patcher, "CoreModelPatcher", side_effect=AssertionError("GGUF loader bypassed its dynamic guard")
    ):
        clip = sd.load_clip([options.checkpoint], model_options={"dtype": torch.float32})
    assert not clip.patcher.is_dynamic()
    assert clip.patcher.attachments["gguf"]
    model = clip.cond_stage_model.qwen3_8b
    packed_count = len(original)
    assert packed_count > 0
    assert backing(clip.cond_stage_model.parameters()) == original
    prompt = "What is the capital of France?"
    tokens = clip.tokenize(prompt)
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
            generated = clip.generate(tokens, do_sample=False, max_length=3, temperature=1.0,
                                      top_k=50, top_p=0.95, min_p=0.0, repetition_penalty=1.0, seed=42)
        finally:
            handle.remove()
        torch.testing.assert_close(first_generation_logits[0], logits, rtol=0, atol=0)
    assert generated[0] == direct_token, (generated, direct_token)
    assert backing(clip.cond_stage_model.parameters()) == original
    clip.patcher.unpatch_model(torch.device("cpu"))
    assert backing(clip.cond_stage_model.parameters()) == original
    assert backing(source.values()) == original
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
        "decoded": clip.decode(generated), "normal_loader": True,
        "public_dynamic_guard": True, "original_packed_storage_identity_and_sha256": True,
        "source_tensors": len(source),
        "first_logits_padding_invariant_exact": True,
        "first_token_matches_direct_forward": True, "reference": reference_report}) + "\n")


if __name__ == "__main__":
    main()
