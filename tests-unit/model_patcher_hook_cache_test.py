import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.hooks import HookGroup, WeightHook
from dinkster_inference.model_patcher import ModelPatcher


def test_cached_hook_replay_preserves_all_keys_and_restores_only_missing_keys():
    cpu = torch.device("cpu")
    weight = torch.tensor([[2.0, -3.0], [5.0, 7.0]])
    bias = torch.tensor([-1.0, 2.0])
    inputs = torch.tensor([[3.0, -2.0], [-1.0, 4.0]])
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    model.load_state_dict({"0.weight": weight, "0.bias": bias})
    patcher = ModelPatcher(model, cpu, cpu)
    all_hook, partial_hook = WeightHook(), WeightHook()
    all_group, partial_group = HookGroup(), HookGroup()
    all_group.add(all_hook)
    partial_group.add(partial_hook)
    all_delta = torch.tensor([[0.5, 1.0], [-2.0, 3.0]])
    partial_delta = torch.tensor([[-1.0, 2.0], [4.0, -0.5]])
    bias_delta = torch.tensor([4.0, -0.5])
    patcher.add_hook_patches(
        all_hook,
        {
            "0.weight": ("diff", (all_delta,)),
            "0.bias": ("diff", (bias_delta,)),
        },
    )
    patcher.add_hook_patches(partial_hook, {"0.weight": ("diff", (partial_delta,))})

    # Warm both groups, then replay full and partial coverage across restores.
    for group, expected_weight, expected_bias in (
        (partial_group, weight + partial_delta, bias),
        (all_group, weight + all_delta, bias + bias_delta),
        (None, weight, bias),
        (all_group, weight + all_delta, bias + bias_delta),
        (partial_group, weight + partial_delta, bias),
        (all_group, weight + all_delta, bias + bias_delta),
        (None, weight, bias),
    ):
        patcher.apply_hooks(group)
        torch.testing.assert_close(
            model(inputs),
            torch.nn.functional.linear(inputs, expected_weight, expected_bias),
            rtol=0,
            atol=0,
        )
    patcher.clean_hooks()
    torch.testing.assert_close(
        model(inputs), torch.nn.functional.linear(inputs, weight, bias), rtol=0, atol=0
    )
