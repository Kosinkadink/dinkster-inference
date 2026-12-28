from types import SimpleNamespace

import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import sd
from dinkster_inference.model_patcher import ModelPatcher


def test_bypass_loader_stacks_and_restores_clones():
    cpu = torch.device("cpu")

    def patcher(prefix, weights):
        model = torch.nn.Module()
        layers = torch.nn.Sequential(*(torch.nn.Linear(1, 1, bias=False) for _ in weights))
        for layer, weight in zip(layers, weights):
            layer.weight = torch.nn.Parameter(torch.tensor([[weight]], dtype=torch.float32))
        model.add_module(prefix, layers)
        model.model_config = SimpleNamespace(unet_config={})
        return ModelPatcher(model, cpu, cpu)

    def lora(layer, model_delta, clip_delta):
        result = {}
        for key, delta in ((f"diffusion_model.{layer}", model_delta), (f"text_encoders.encoder.{layer}", clip_delta)):
            result[key + ".lora_up.weight"] = torch.tensor([[delta]], dtype=torch.float32)
            result[key + ".lora_down.weight"] = torch.ones(1, 1)
        return result

    model = patcher("diffusion_model", [2.0, 3.0])
    clip = sd.CLIP(no_init=True)
    clip.patcher = patcher("encoder", [4.0, 5.0])
    clip.cond_stage_model = clip.patcher.model
    clip.tokenizer = None
    clip.tokenizer_metadata = {}
    clip.layer_idx = None
    clip.tokenizer_options = {}
    clip.use_clip_schedule = False
    clip.apply_hooks_to_conds = None
    a = lora(0, 8.0, 4.0)
    model_a, clip_a = sd.load_bypass_lora_for_models(model, clip, a, 0.5, -0.5)

    # Same layer and different layer, with independent MODEL/CLIP strengths.
    cases = [(model_a, clip_a, 18.0, 10.0)]
    model_a.patch_model(cpu)
    clip_a.patcher.patch_model(cpu)
    try:
        for layer, prefix, model_expected, clip_expected in (
            (0, "", 15.0, 25.0),
            (1, "", 12.0, 16.0),
            (0, "diffusion_model.", 15.0, 10.0),
            (0, "text_encoders.", 18.0, 25.0),
            (0, "unmatched.", 18.0, 10.0),
        ):
            weights = {key: value for key, value in lora(layer, 4.0, 2.0).items() if key.startswith(prefix)}
            stacked = sd.load_bypass_lora_for_models(model_a, clip_a, weights, -0.25, 1.5)
            # Releasing an unused clone must not remove the active source's wrappers.
            stacked[0].detach(unpatch_all=False)
            assert model_a.model.diffusion_model(torch.ones(1, 1)).item() == 18.0
            stacked[1].patcher.detach(unpatch_all=False)
            assert clip_a.cond_stage_model.encoder(torch.ones(1, 1)).item() == 10.0
            cases.append((*stacked, model_expected, clip_expected))
    finally:
        clip_a.patcher.unpatch_model()
        model_a.unpatch_model()
    for model_case, clip_case, model_expected, clip_expected in cases[1:]:
        for current, prefix, expected, base in (
            (model_case, "diffusion_model", model_expected, 6.0),
            (clip_case.patcher, "encoder", clip_expected, 20.0),
        ):
            current.inject_model()
            try:
                assert getattr(current.model, prefix)(torch.ones(1, 1)).item() == expected
            finally:
                current.eject_model()
            assert getattr(current.model, prefix)(torch.ones(1, 1)).item() == base
    third = sd.load_bypass_lora_for_models(cases[1][0], cases[1][1], a, 0.25, -0.25)
    cases.append((*third, 21.0, 20.0))
    mixed = lora(1, 4.0, 2.0)
    mixed["diffusion_model.0.diff"] = torch.tensor([[2.0]])
    mixed["text_encoders.encoder.0.diff"] = torch.tensor([[2.0]])
    mixed_stack = sd.load_bypass_lora_for_models(model_a, clip_a, mixed, -0.25, 1.5)
    cases.append((*mixed_stack, 11.0, 40.0))
    zero = sd.load_bypass_lora_for_models(model_a, clip_a, a, 0.0, 0.0)
    cases.extend([(*zero, 18.0, 10.0), (model, clip, 6.0, 20.0), (model_a, clip_a, 18.0, 10.0)])

    # An external group wraps the same layer with two items before the loader's group.
    other, _ = sd.load_bypass_lora_for_models(model, None, lora(0, 4.0, 0.0), -0.25, 0.0)
    grouped = model.clone()
    grouped.set_injections("external", [*model_a.get_injections("bypass_lora"), *other.get_injections("bypass_lora")])
    grouped, _ = sd.load_bypass_lora_for_models(grouped, None, lora(0, 2.0, 0.0), 1.0, 0.0)
    cases.append((grouped, clip, 21.0, 20.0))

    for model_case, clip_case, model_expected, clip_expected in cases:
        for current, prefix, expected, base in (
            (model_case, "diffusion_model", model_expected, 6.0),
            (clip_case.patcher, "encoder", clip_expected, 20.0),
        ):
            layers = getattr(current.model, prefix)
            original_forwards = [layer.forward for layer in layers]
            original_weights = [layer.weight.detach().clone() for layer in layers]
            for _ in range(2):
                current.patch_model(cpu)
                try:
                    assert layers(torch.ones(1, 1)).item() == expected
                finally:
                    current.unpatch_model()
                assert layers(torch.ones(1, 1)).item() == base
                for layer, forward, weight in zip(layers, original_forwards, original_weights):
                    assert layer.forward == forward
                    assert not getattr(layer, "comfy_force_forward", False)
                    torch.testing.assert_close(layer.weight, weight, rtol=0, atol=0)

    # Float32 addition makes wrapper order observable: (2**24 - 2**24) + 1 != (2**24 + 1) - 2**24.
    ordered = patcher("diffusion_model", [float(2**24)])
    subtract = lora(0, -float(2**24), 0.0)
    add = lora(0, 1.0, 0.0)
    for first, second, expected in ((subtract, add, 1.0), (add, subtract, 0.0)):
        first_model, _ = sd.load_bypass_lora_for_models(ordered, None, first, 1.0, 0.0)
        stacked, _ = sd.load_bypass_lora_for_models(first_model, None, second, 1.0, 0.0)
        for _ in range(2):
            stacked.patch_model(cpu)
            try:
                assert stacked.model.diffusion_model(torch.ones(1, 1)).item() == expected
            finally:
                stacked.unpatch_model()
            assert ordered.model.diffusion_model(torch.ones(1, 1)).item() == float(2**24)
