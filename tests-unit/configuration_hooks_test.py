import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import hooks, sampler_helpers, samplers
from dinkster_inference.controlnet import ControlBase
from dinkster_inference.model_patcher import ModelPatcher


class RoutingPatcher(ModelPatcher):
    """Exercise the guider's dynamic routing decision without native device loading."""

    def is_dynamic(self):
        return True

    def get_non_dynamic_delegate(self):
        return ModelPatcher(self.model, self.load_device, self.offload_device)


class CustomOptionsHook(hooks.TransformerOptionsHook):
    pass


def test_filtered_empty_hooks_can_be_reused_for_dynamic_conditioning():
    cpu = torch.device("cpu")
    patcher = RoutingPatcher(torch.nn.Linear(2, 2), cpu, cpu)
    removed = hooks.HookGroup()
    removed.add(hooks.WeightHook())
    registered = hooks.HookGroup()
    registered.add(hooks.TransformerOptionsHook({}))
    conds = {"positive": [{"hooks": removed}]}
    samplers.filter_registered_hooks_on_conds(conds, {"registered_hooks": registered})
    assert conds["positive"][0]["hooks"] is None
    guider = samplers.CFGGuider(patcher)
    guider.set_conds([[None, conds["positive"][0]]], [[None, {}]])
    assert guider.model_patcher is patcher
    sampler_helpers.prepare_model_patcher(
        patcher, guider.original_conds, guider.model_options
    )


@pytest.mark.parametrize("with_bias", [False, True])
def test_cached_maxspeed_hooks_preserve_full_and_partial_coverage(with_bias):
    cpu = torch.device("cpu")
    model = torch.nn.Linear(2, 1, bias=with_bias)
    weight = torch.tensor([[2.0, -1.0]])
    bias = torch.tensor([0.5]) if with_bias else None
    model.load_state_dict({"weight": weight, **({"bias": bias} if with_bias else {})})
    patcher = ModelPatcher(model, cpu, cpu)
    patcher.set_hook_mode(hooks.EnumHookMode.MaxSpeed)
    full_delta = torch.tensor([[1.0, 0.5]])
    partial_delta = torch.tensor([[-0.5, 2.0]])
    groups = []
    for delta, include_bias in ((full_delta, with_bias), (partial_delta, False)):
        hook = hooks.WeightHook()
        patches = {"weight": ("diff", (delta,))}
        if include_bias:
            patches["bias"] = ("diff", (torch.tensor([-0.25]),))
        patcher.add_hook_patches(hook, patches)
        group = hooks.HookGroup()
        group.add(hook)
        groups.append(group)
    x = torch.tensor([[3.0, 2.0], [-1.0, 4.0]])
    plain = torch.nn.functional.linear(x, weight, bias)
    full = torch.nn.functional.linear(x, weight + full_delta, bias - 0.25 if with_bias else None)
    partial = torch.nn.functional.linear(x, weight + partial_delta, bias)
    try:
        for _ in range(2):
            # Returning to the full group consumes an empty remaining-key set;
            # returning to the partial group must restore the previous bias only.
            for group, expected in ((groups[0], full), (groups[1], partial),
                                    (groups[0], full), (groups[1], partial), (None, plain)):
                patcher.apply_hooks(group)
                torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
        patcher.apply_hooks(groups[0])
        patcher.clean_hooks()
        torch.testing.assert_close(model(x), plain, rtol=0, atol=0)
        # Clearing the cache must also allow a fresh application and normal cleanup.
        patcher.apply_hooks(groups[0])
        torch.testing.assert_close(model(x), full, rtol=0, atol=0)
    finally:
        patcher.cleanup()
    torch.testing.assert_close(model(x), plain, rtol=0, atol=0)
    torch.testing.assert_close(model.weight, weight, rtol=0, atol=0)
    if with_bias:
        torch.testing.assert_close(model.bias, bias, rtol=0, atol=0)


@pytest.mark.parametrize("scope", list(hooks.EnumHookScope))
@pytest.mark.parametrize("weight_first", [False, True])
@pytest.mark.parametrize("preregister", [False, True])
def test_static_mixed_hooks_replay_once(scope, weight_first, preregister):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Conv2d(2, 2, 1)
            self.current_patcher = None

        def memory_required(self, *args, **kwargs):
            return 0

        def apply_model(self, x, timestep, transformer_options):
            output = self.projection(x)
            for transform in transformer_options.get("patches", {}).get("output", []):
                output = transform(output)
            return output

    cpu = torch.device("cpu")
    weight = torch.tensor([[2.0, -3.0], [5.0, 7.0]]).reshape(2, 2, 1, 1)
    bias = torch.tensor([-1.0, 2.0])

    def factory(disable_dynamic=False):
        model = Model()
        model.load_state_dict({"projection.weight": weight, "projection.bias": bias})
        return ModelPatcher(model, cpu, cpu)

    source = factory()
    additional = factory()
    delta = torch.ones_like(weight) * 0.5
    weight_hook = hooks.WeightHook()
    weight_hook.need_weight_init = False
    weight_hook.weights = {"projection.weight": ("diff", (delta,))}
    # Existing registrations must survive replay without being added twice.
    if preregister:
        source.add_hook_patches(weight_hook, weight_hook.weights)

    def transform(output):
        return output * -0.5 + 1.5

    options_hook = hooks.TransformerOptionsHook(
        {"patches": {"output": [transform]}}, hook_scope=scope
    )
    group = hooks.HookGroup()
    for hook in (
        [weight_hook, options_hook] if weight_first else [options_hook, weight_hook]
    ):
        group.add(hook)
    group.add(hooks.AdditionalModelsHook([additional]))
    guider = samplers.CFGGuider(source)
    guider.set_conds([[None, {"hooks": group}]], [[None, {}]])
    delegate = guider.model_patcher
    assert type(delegate) is ModelPatcher
    assert delegate is source
    sampler_helpers.prepare_model_patcher(
        delegate, guider.original_conds, guider.model_options
    )
    assert sampler_helpers.get_additional_models_from_model_options(
        guider.model_options
    ) == [additional]
    delegate.pre_run()
    x = torch.tensor([[[[3.0, -1.0]], [[-2.0, 4.0]]]])
    plain = torch.nn.functional.conv2d(x, weight, bias)
    weighted = torch.nn.functional.conv2d(x, weight + delta, bias)
    negative_expected = (
        transform(plain) if scope == hooks.EnumHookScope.AllConditioning else plain
    )
    for _ in range(3):
        positive, negative = samplers.calc_cond_batch(
            delegate.model,
            [guider.original_conds["positive"], guider.original_conds["negative"]],
            x,
            torch.tensor([0.5]),
            guider.model_options,
        )
        torch.testing.assert_close(positive, transform(weighted), rtol=0, atol=0)
        torch.testing.assert_close(negative, negative_expected, rtol=0, atol=0)
        delegate.clean_hooks()
        torch.testing.assert_close(delegate.model.projection(x), plain, rtol=0, atol=0)


def test_configuration_hooks_sample_without_reloading_and_restore_cpu_outputs():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Conv2d(2, 2, 1)
            self.current_patcher = None

        def memory_required(self, *args, **kwargs):
            return 0

        def apply_model(self, x, timestep, transformer_options):
            return self.projection(x) * transformer_options.get(
                "scale", 1.0
            ) + transformer_options.get("shift", 0.0)

    cpu = torch.device("cpu")
    model = Model()
    weight = torch.tensor([[2.0, -3.0], [5.0, 7.0]]).reshape(2, 2, 1, 1)
    bias = torch.tensor([-1.0, 2.0])
    model.load_state_dict({"projection.weight": weight, "projection.bias": bias})
    # No device loading occurs: configuration hooks must not query the destination's VRAM.
    patcher = RoutingPatcher(model, torch.device("cuda:0"), cpu)
    additional = ModelPatcher(torch.nn.Linear(2, 2), cpu, cpu)
    group = hooks.HookGroup()
    group.add(
        hooks.TransformerOptionsHook(
            {"scale": -0.5, "shift": 1.5},
            hook_scope=hooks.EnumHookScope.HookedOnly,
        )
    )
    group.add(hooks.AdditionalModelsHook([additional]))
    guider = samplers.CFGGuider(patcher)
    guider.set_conds([[None, {"hooks": group}]], [[None, {}]])
    assert guider.model_patcher is patcher
    sampler_helpers.prepare_model_patcher(
        patcher, guider.original_conds, guider.model_options
    )
    assert sampler_helpers.get_additional_models_from_model_options(
        guider.model_options
    ) == [additional]
    patcher.pre_run()
    x = torch.tensor([[[[3.0, -1.0]], [[-2.0, 4.0]]]])
    plain = torch.nn.functional.conv2d(x, weight, bias)
    timestep = torch.tensor([0.5])
    for _ in range(2):
        positive, negative = samplers.calc_cond_batch(
            model,
            [guider.original_conds["positive"], guider.original_conds["negative"]],
            x,
            timestep,
            guider.model_options,
        )
        torch.testing.assert_close(positive, plain * -0.5 + 1.5, rtol=0, atol=0)
        torch.testing.assert_close(negative, plain, rtol=0, atol=0)
        patcher.clean_hooks()
        torch.testing.assert_close(model.projection(x), plain, rtol=0, atol=0)
        torch.testing.assert_close(model.projection.weight, weight, rtol=0, atol=0)
        torch.testing.assert_close(model.projection.bias, bias, rtol=0, atol=0)

    # Switching away from a static weight hook must restore weights before options run.
    static = ModelPatcher(model, cpu, cpu)
    weight_hook = hooks.WeightHook()
    weight_group = hooks.HookGroup()
    weight_group.add(weight_hook)
    delta = torch.ones_like(weight) * 0.5
    static.add_hook_patches(weight_hook, {"projection.weight": ("diff", (delta,))})
    static.apply_hooks(weight_group)
    torch.testing.assert_close(
        model.projection(x),
        torch.nn.functional.conv2d(x, weight + delta, bias),
        rtol=0,
        atol=0,
    )
    options = static.apply_hooks(group)
    torch.testing.assert_close(
        model.apply_model(x, timestep, options), plain * -0.5 + 1.5, rtol=0, atol=0
    )
    static.clean_hooks()
    torch.testing.assert_close(model.projection(x), plain, rtol=0, atol=0)


@pytest.mark.parametrize(
    "hook_type",
    [
        hooks.TransformerOptionsHook,
        hooks.AdditionalModelsHook,
        hooks.WeightHook,
        hooks.ObjectPatchHook,
        hooks.InjectionsHook,
        CustomOptionsHook,
    ],
)
@pytest.mark.parametrize("location", ["direct", "previous_control"])
def test_configuration_routing_keeps_unsupported_hooks_on_the_delegate(
    hook_type, location
):
    cpu = torch.device("cpu")
    patcher = RoutingPatcher(torch.nn.Linear(2, 2), cpu, cpu)
    safe = hooks.HookGroup()
    safe.add(hooks.TransformerOptionsHook({}))
    tested = hooks.HookGroup()
    tested.add(hooks.AdditionalModelsHook([]))
    tested.add(hook_type())
    if location == "direct":
        options = {"hooks": tested}
    else:
        control, previous = ControlBase(), ControlBase()
        control.extra_hooks = safe
        control.previous_controlnet = previous
        previous.extra_hooks = tested
        options = {"control": control}
    guider = samplers.CFGGuider(patcher)
    if hook_type is hooks.WeightHook:
        with pytest.raises(ValueError, match="Unsupported scheduled bypass"):
            guider.set_conds([[None, {"hooks": safe}]], [[None, options]])
        assert guider.model_patcher is patcher and guider.original_conds == {}
        return
    guider.set_conds([[None, {"hooks": safe}]], [[None, options]])
    supported = hook_type in (hooks.TransformerOptionsHook, hooks.AdditionalModelsHook)
    assert (guider.model_patcher is patcher) == supported


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_managed_placement_context_tracks_converted_weights_and_restores_modes(
    monkeypatch, tracked, fail
):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from dinkster_inference import model_management, model_prefetch
    from dinkster_inference.model_patcher import ModelPatcherDynamic
    from dinkster_inference.patcher_extension import CallbacksMP
    from dinkster_inference.text_encoders.llama import RMSNorm

    model = torch.nn.Sequential(RMSNorm(7, dtype=torch.bfloat16, device="cpu"))
    model[0].weight.requires_grad_(False)
    source = model[0].weight
    monkeypatch.setattr(
        model_management.dinkster_aimdo.host_buffer, "HostBuffer",
        lambda *args: SimpleNamespace(size=0),
    )
    patcher = ModelPatcherDynamic(model, torch.device("meta"), torch.device("cpu"))
    patcher.model.dynamic_pins[patcher.load_device]["hostbufs_initialized"] = True
    monkeypatch.setattr(patcher, "_vbar_get", lambda create=False: None)
    loaded = model_management.LoadedModel(patcher)

    @contextmanager
    def caller_placement():
        with torch.inference_mode(False), torch.no_grad():
            yield

    if tracked:
        monkeypatch.setattr(model_management, "managed_weight_placement", caller_placement)

    def check_placed(*args):
        assert not torch.is_grad_enabled()
        assert torch.is_inference_mode_enabled() != tracked
        assert model[0].weight.device.type == "meta"
        assert model[0].weight.is_inference() != tracked
        signature = model_prefetch._graph_weights((model,))
        assert (signature == model_prefetch._graph_weights((model,))) == tracked
        if tracked:
            model[0].weight.add_(1)
            assert signature != model_prefetch._graph_weights((model,))
        if fail:
            raise ValueError("placement failed")

    patcher.add_callback(CallbacksMP.ON_LOAD, check_placed)
    try:
        with torch.inference_mode():
            if fail:
                with pytest.raises(ValueError, match="placement failed"):
                    loaded.model_use_more_vram(1024)
            else:
                assert loaded.model_use_more_vram(1024) is None
            assert torch.is_inference_mode_enabled()
            assert not torch.is_grad_enabled()
        assert not torch.is_inference_mode_enabled()
    finally:
        patcher.restore_loaded_backups()
        patcher.model.dynamic_patchers.discard(id(patcher))
    assert model[0].weight.data_ptr() == source.data_ptr()
    assert not model[0].weight.is_inference()
