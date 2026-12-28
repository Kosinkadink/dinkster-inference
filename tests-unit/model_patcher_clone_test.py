import gc

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.hooks import HookGroup, WeightHook
from dinkster_inference.model_patcher import ModelPatcher, ModelPatcherDynamic
from dinkster_inference.patcher_extension import CallbacksMP, PatcherInjection


@pytest.mark.parametrize("clone_route", ["factory", "override"])
@pytest.mark.parametrize("injected_before_failure", [False, True])
def test_fresh_clone_keeps_applied_state_with_its_model(
    clone_route, injected_before_failure
):
    cpu = torch.device("cpu")
    weights = torch.tensor([[2.0, -3.0], [5.0, 7.0]])
    bias = torch.tensor([-1.0, 2.0])
    inputs = torch.tensor([[3.0, -2.0]])

    def factory(disable_dynamic=False):
        model = torch.nn.Sequential(torch.nn.Linear(2, 2))
        model.load_state_dict({"0.weight": weights, "0.bias": bias})
        model.injected = False
        return ModelPatcherDynamic(model, cpu, cpu)

    source = factory()
    assert type(source) is ModelPatcher
    source.cached_patcher_init = (factory, ())
    source.set_injections(
        "test",
        [
            PatcherInjection(
                lambda p: setattr(p.model, "injected", True),
                lambda p: setattr(p.model, "injected", False),
            )
        ],
    )
    hook = WeightHook()
    group = HookGroup()
    group.add(hook)
    delta = torch.tensor([[0.5, 1.0], [-2.0, 3.0]])
    source.add_hook_patches(hook, {"0.weight": ("diff", (delta,))})
    source.patch_model(cpu)
    source.apply_hooks(group)
    expected_hooked = torch.nn.functional.linear(inputs, weights + delta, bias)
    expected_plain = torch.nn.functional.linear(inputs, weights, bias)
    torch.testing.assert_close(source.model(inputs), expected_hooked)
    assert source.model.injected

    # Ordinary clones still refer to the same applied weights and restore ledger.
    shared = source.clone()
    shared.apply_hooks(None)
    torch.testing.assert_close(source.model(inputs), expected_plain)
    source.apply_hooks(group, force_apply=True)

    if clone_route == "factory":
        independent = source.clone(force_deepcopy=True)
        independent_weights = weights
    else:
        target = factory()
        independent_weights = weights * 2
        target.model.load_state_dict({"0.weight": independent_weights, "0.bias": bias})
        independent = source.clone(model_override=target.get_clone_model_override())
    independent.apply_hooks(group)
    torch.testing.assert_close(
        independent.model(inputs),
        torch.nn.functional.linear(inputs, independent_weights + delta, bias),
    )
    independent.apply_hooks(None)
    torch.testing.assert_close(
        independent.model(inputs),
        torch.nn.functional.linear(inputs, independent_weights, bias),
    )
    torch.testing.assert_close(source.model(inputs), expected_hooked)
    assert not independent.model.injected
    assert source.model.injected

    independent.patch_model(cpu)
    assert independent.model.injected
    independent.unpatch_model(cpu)
    assert not independent.model.injected
    torch.testing.assert_close(source.model(inputs), expected_hooked)
    assert source.model.injected

    # Failed loading of a fresh clone must not consume the source's hook backup.
    failed = source.clone(force_deepcopy=True)
    bias_delta = torch.tensor([4.0, -0.5])
    failed.add_patches({"0.bias": ("diff", (bias_delta,))})
    failed.apply_hooks(group)
    if injected_before_failure:
        failed.inject_model()
    failures = [True]

    def fail_load(*unused):
        if failures:
            failures.pop()
            raise RuntimeError("load failed")

    failed.add_callback(CallbacksMP.ON_LOAD, fail_load)
    with pytest.raises(RuntimeError, match="load failed"):
        failed.partially_load(cpu, extra_memory=failed.model_size() + 1)
    torch.testing.assert_close(failed.model(inputs), expected_plain)
    assert not failed.model.injected
    torch.testing.assert_close(source.model(inputs), expected_hooked)
    assert source.model.injected
    failed.partially_load(cpu, extra_memory=failed.model_size() + 1)
    torch.testing.assert_close(
        failed.model(inputs),
        torch.nn.functional.linear(inputs, weights, bias + bias_delta),
    )
    assert failed.model.injected
    failed.unpatch_model(cpu)
    torch.testing.assert_close(failed.model(inputs), expected_plain)
    del failed, independent
    gc.collect()
    torch.testing.assert_close(source.model(inputs), expected_hooked)
    assert source.model.injected
    source.unpatch_model(cpu)
    torch.testing.assert_close(source.model(inputs), expected_plain)
    assert not source.model.injected
