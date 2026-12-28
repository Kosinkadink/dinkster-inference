"""How the sampler blends the predictions of masked conditionings, on CPU with a model that returns a constant per prompt.

Each prompt's prediction is a constant, so the blended value at a latent position shows the weight every
conditioning got there. The conditionings are built with the library calls the conditioning nodes use
(`set_conds_props`, `set_default_conds_and_combine`) and blended by `samplers.calc_cond_batch`. Expected values
are worked out by hand from the rule under test, not read from the code.
"""
import json
import sys

import torch

from dinkster_inference.cli_args import args

args.cpu = True

import dinkster_inference.conds as conds_module
import dinkster_inference.hooks as hooks
import dinkster_inference.sampler_helpers as sampler_helpers
import dinkster_inference.samplers as samplers

BASE, FIRST, SECOND = 2.0, 10.0, 20.0
HEIGHT = WIDTH = 8


class Patcher:
    def __init__(self):
        self.groups = []

    def prepare_hook_patches_current_keyframe(self, *a):
        pass

    def prepare_state(self, *a):
        pass

    def apply_hooks(self, hooks):
        self.groups.append(hooks)
        return {}

    def get_free_memory(self, device):
        return 0


class Model:
    def __init__(self):
        self.current_patcher = Patcher()
        self.calls = 0

    def memory_required(self, shape, cond_shapes={}):
        return 1

    def apply_model(self, x, t, c_crossattn=None, **kw):
        self.calls += 1
        return c_crossattn.reshape(x.shape[0], 1, 1, 1).expand_as(x).clone()


def prompt(value):
    return [[torch.full((1, 1, 1), value), {}]]


def mask(left, right=None):
    out = torch.full((1, HEIGHT, WIDTH), float(left))
    if right is not None:
        out[..., WIDTH // 2:] = float(right)
    return out


def blend(regions, base, hooked=False):
    """`regions` is (value, mask) pairs; `base` is None, "default" or "plain". Returns left value, right value, model calls, hook groups applied."""
    added = []
    for value, region_mask in regions:
        group = hooks.create_hook_lora({}, 1.0, 0.0) if hooked else None
        added.append(hooks.set_conds_props([prompt(value)], 1.0, "default", mask=region_mask, hooks=group)[0])
    positive = hooks.combine_conditioning(added)
    if base == "default":
        positive = hooks.set_default_conds_and_combine([positive], [prompt(BASE)])[0]
    elif base == "plain":
        positive = hooks.combine_conditioning([positive, prompt(BASE)])
    converted = sampler_helpers.convert_cond(positive)
    for c in converted:
        c["model_conds"] = {"c_crossattn": conds_module.CONDRegular(c["cross_attn"])}
    x = torch.zeros(1, 4, HEIGHT, WIDTH)
    samplers.resolve_areas_and_cond_masks_multidim(converted, x.shape[2:], "cpu")
    model = Model()
    out = samplers.calc_cond_batch(model, [converted], x, torch.tensor([1.0]), {})[0]
    left, right = out[..., : WIDTH // 2], out[..., WIDTH // 2:]
    assert left.min() == left.max() and right.min() == right.max()
    return float(left.max()), float(right.max()), model.calls, len({id(g) for g in model.current_patcher.groups})


CASES = [
    # name, regions, base, expected left, expected right, expected model calls
    ("one region at 0.25, base prompt as default", [(FIRST, mask(0.25))], "default", 0.25 * FIRST + 0.75 * BASE, 0.25 * FIRST + 0.75 * BASE, 2),
    ("one region on the left half, default", [(FIRST, mask(1, 0))], "default", FIRST, BASE, 2),
    ("one region of ones, default", [(FIRST, mask(1))], "default", FIRST, FIRST, 1),
    ("one region of zeros, default", [(FIRST, mask(0))], "default", BASE, BASE, 2),
    ("two regions of ones, default", [(FIRST, mask(1)), (SECOND, mask(1))], "default", (FIRST + SECOND) / 2, (FIRST + SECOND) / 2, 2),
    ("regions at 1 and 0.5, default", [(FIRST, mask(1)), (SECOND, mask(0.5))], "default", (FIRST + 0.5 * SECOND) / 1.5, (FIRST + 0.5 * SECOND) / 1.5, 2),
    ("regions at 0.25 and 0.25, default", [(FIRST, mask(0.25)), (SECOND, mask(0.25))], "default",
     0.25 * FIRST + 0.25 * SECOND + 0.5 * BASE, 0.25 * FIRST + 0.25 * SECOND + 0.5 * BASE, 3),
    ("one region at 0.25, base prompt combined without default", [(FIRST, mask(0.25))], "plain", (BASE + 0.25 * FIRST) / 1.25, (BASE + 0.25 * FIRST) / 1.25, 2),
    ("one region of ones, base prompt combined without default", [(FIRST, mask(1))], "plain", (BASE + FIRST) / 2, (BASE + FIRST) / 2, 2),
    ("one region on the left half, no base prompt", [(FIRST, mask(1, 0))], None, FIRST, 0.0, 1),
]

rows, ok = [], True
for name, regions, base, expected_left, expected_right, expected_calls in CASES:
    for hooked in (False, True):
        left, right, calls, groups = blend(regions, base, hooked)
        passed = abs(left - expected_left) < 1e-5 and abs(right - expected_right) < 1e-5 and calls == expected_calls
        ok = ok and passed
        rows.append({"case": name, "regions_carry_hooks": hooked, "left": left, "right": right, "expected_left": expected_left,
                     "expected_right": expected_right, "model_calls": calls, "expected_model_calls": expected_calls,
                     "hook_groups_applied": groups, "as_expected": passed})
        print(f"{'ok  ' if passed else 'FAIL'} {name} | hooks {hooked} | left {left:.4f} (expected {expected_left:.4f}) | right {right:.4f} "
              f"(expected {expected_right:.4f}) | model calls {calls} (expected {expected_calls}) | groups applied {groups}")
print("library", samplers.__file__)
print("all as expected", ok)
if len(sys.argv) > 1:
    with open(sys.argv[1], "w", encoding="ascii") as handle:
        json.dump({"library": samplers.__file__, "torch": torch.__version__, "rows": rows, "all_as_expected": ok}, handle, indent=1)
