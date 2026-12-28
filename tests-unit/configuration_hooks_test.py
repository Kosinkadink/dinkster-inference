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
    guider.set_conds([[None, {"hooks": safe}]], [[None, options]])
    supported = hook_type in (hooks.TransformerOptionsHook, hooks.AdditionalModelsHook)
    assert (guider.model_patcher is patcher) == supported
