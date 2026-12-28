"""Encoder calls own shared model state from preparation through failure cleanup."""

import copy
import contextvars
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import bg_removal_model, clip_vision, hooks, memory_reservations, model_management, model_patcher, model_state, sd  # noqa: E402


@pytest.mark.parametrize("route", ["plain", "scheduled", "scheduled_plain", "generate", "vision", "background"])
@pytest.mark.parametrize("pause_at", ["prepare", "forward"])
def test_encoder_execution_contains_shared_state_and_recovers(monkeypatch, route, pause_at):
    entered, resume = Event(), Event()

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([3.0]))
            self.options = {}
            self.calls = 0
            self.paused = False
            self.fail = False

        def visit(self, phase):
            self.calls += 1
            if self.paused and phase == pause_at and not entered.is_set():
                entered.set()
                assert resume.wait(10), "encoder was not released"
                if self.fail:
                    raise RuntimeError("encoder failed")

        def reset_clip_options(self):
            self.visit("prepare")
            self.options.clear()

        def set_clip_options(self, options):
            self.options.update(options)

        def encode_token_weights(self, tokens):
            self.visit("forward")
            return tokens * self.weight, self.weight

        def generate(self, tokens, **kwargs):
            return self.encode_token_weights(tokens)[0]

        def forward(self, pixel_values, **kwargs):
            self.visit("forward")
            value = pixel_values * self.weight
            return value if route == "background" else (value, value + 1, value + 2, None)

    def make(model=None):
        model = Encoder() if model is None else model
        patcher = model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
        if route in ("plain", "scheduled", "scheduled_plain", "generate"):
            encoder = sd.CLIP(no_init=True)
            encoder.cond_stage_model = model
            encoder.layer_idx = 4
            encoder.use_clip_schedule = route == "scheduled"
            encoder.apply_hooks_to_conds = None
            patcher.is_clip = True
            if route == "scheduled":
                patcher.forced_hooks = hooks.HookGroup()
                patcher.forced_hooks.add(hooks.WeightHook())
        else:
            cls = clip_vision.ClipVisionModel if route == "vision" else bg_removal_model.BackgroundRemovalModel
            encoder = cls.__new__(cls)
            encoder.model = model
            encoder.load_device = torch.device("cpu")
            encoder.dtype = torch.float32
            encoder.model_type = "clip_vision_model"
            encoder.image_size = 2
            encoder.image_mean = encoder.image_std = [0.5] * 3
            encoder.return_all_hidden_states = False
        encoder.patcher = patcher
        return encoder

    original_load = model_management.load_models_gpu

    def load(patchers, **kwargs):
        for patcher in patchers:
            if route in ("vision", "background"):
                patcher.model.visit("prepare")
        return original_load(patchers, **kwargs)

    monkeypatch.setattr(model_management, "current_loaded_models", [])
    monkeypatch.setattr(model_management, "load_models_gpu", load)
    monkeypatch.setattr(clip_vision.dinkster_inference.clip_model, "clip_preprocess", lambda image, **kwargs: image.movedim(-1, 1))
    monkeypatch.setattr(model_management, "register_ephemeral_model", lambda state: None)
    tokens = torch.tensor([2.0])
    image = torch.full((1, 2, 2, 3), 0.25)

    def run(encoder):
        if route == "plain":
            return encoder.encode_from_tokens(tokens)
        if route in ("scheduled", "scheduled_plain"):
            return encoder.encode_from_tokens_scheduled(tokens, show_pbar=False)[0][0]
        if route == "generate":
            return encoder.generate(tokens)
        if route == "vision":
            return encoder.encode_image(image).image_embeds
        return encoder.encode_image(image, image_size=2)

    first = make()
    shared = make(first.patcher.model)
    independent = make()
    expected = run(first)
    first.patcher.model.paused = first.patcher.model.fail = True
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            active = pool.submit(run, first)
            try:
                assert entered.wait(10), "encoder did not reach its mutation boundary"
                before = (first.patcher.model.calls, copy.copy(first.patcher.model.options))
                for contender in (first, shared):
                    with pytest.raises(memory_reservations.AdmissionRefused) as refusal:
                        run(contender)
                    assert refusal.value.reason == memory_reservations.MODEL_IN_USE
                    assert refusal.value.temporary
                    assert (first.patcher.model.calls, first.patcher.model.options) == before
                torch.testing.assert_close(run(independent), expected)
            finally:
                resume.set()
            with pytest.raises(RuntimeError, match="encoder failed"):
                active.result(timeout=10)
    finally:
        resume.set()
        first.patcher.model.paused = first.patcher.model.fail = False
    # Failure released execution, and a nested caller in the same job keeps ownership
    # until its outer scope ends rather than rejecting itself or releasing too early.
    with memory_reservations.job(), memory_reservations.executing([shared.patcher]):
        torch.testing.assert_close(run(shared), expected)
        with ThreadPoolExecutor(max_workers=1) as pool:
            with pytest.raises(memory_reservations.AdmissionRefused):
                pool.submit(run, first).result(timeout=10)
    torch.testing.assert_close(run(first), expected)


def test_sibling_generation_cannot_replace_state_when_only_the_encoder_is_claimed(monkeypatch):
    cpu = torch.device("cpu")

    class Values(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("k", torch.empty(4))

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([3.0]))
            self.options = {}

        def reset_clip_options(self):
            self.options.clear()

        def set_clip_options(self, options):
            self.options.update(options)

        def generate(self, tokens, **kwargs):
            selected = self.options["model_state"].load(Values(), cpu)
            return selected.k * tokens

    def clip(model=None):
        encoder = sd.CLIP(no_init=True)
        encoder.cond_stage_model = Encoder() if model is None else model
        encoder.patcher = model_patcher.ModelPatcher(encoder.cond_stage_model, cpu, cpu)
        return encoder

    def state(value):
        return model_state.ModelState({"k": torch.full((4,), float(value))})

    monkeypatch.setattr(model_management, "current_loaded_models", [])
    first = clip()
    shared = clip(first.cond_stage_model)
    shared.patcher = first.patcher.clone()
    independent = clip()
    start, other, nested = state(1), state(7), state(3)
    tokens = torch.tensor([2.0])
    with memory_reservations.job():
        sibling = contextvars.copy_context()
        # Only the encoder is named. Its attached writable state is not an execution claim.
        with memory_reservations.executing([first.patcher]):
            torch.testing.assert_close(first.generate(tokens, state=start), torch.full((4,), 2.0))
            selected = start.patcher.model
            attached = first.patcher.get_attachment("model_state_model")
            options = dict(first.cond_stage_model.options)
            for contender in (first, shared):
                with pytest.raises(memory_reservations.AdmissionRefused) as refused:
                    sibling.run(contender.generate, tokens, state=other)
                assert refused.value.reason == memory_reservations.MODEL_IN_USE and refused.value.temporary
                assert first.cond_stage_model.options == options
                assert first.patcher.get_attachment("model_state_model") is attached
                assert start.patcher.attachments["model_state"] is start._values
                assert other.patcher is None and other.owner is None
                torch.testing.assert_close(selected.k, torch.ones(4))
                torch.testing.assert_close(other.tensors["k"], torch.full((4,), 7.0))
            # An unrelated encoder and a genuine nested caller remain admitted.
            torch.testing.assert_close(sibling.run(independent.generate, tokens, state=state(5)), torch.full((4,), 10.0))
            torch.testing.assert_close(first.generate(tokens, state=nested), torch.full((4,), 6.0))
            assert nested.patcher.model is selected
        torch.testing.assert_close(sibling.run(shared.generate, tokens, state=other), torch.full((4,), 14.0))
        assert other.patcher.model is selected
