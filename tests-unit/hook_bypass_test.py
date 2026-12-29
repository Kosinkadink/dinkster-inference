"""Weight hooks on the dynamic patcher: same result as patched weights, without touching the weights."""
import copy
import concurrent.futures
import contextlib
import threading
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from dinkster_inference.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import dinkster_inference.hook_bypass
import dinkster_inference.hooks
import dinkster_inference.model_patcher
import dinkster_inference.ops
from dinkster_inference import hooks, sampler_helpers, samplers
from dinkster_inference import memory_reservations, multigpu
from dinkster_inference.controlnet import ControlBase
from dinkster_inference.weight_adapter.lora import LoRAAdapter

CPU = torch.device("cpu")


@pytest.mark.parametrize("route", ["direct", "worker", "single_sampler", "multi_sampler"])
@pytest.mark.parametrize("failure", [RuntimeError, dinkster_inference.model_management.InterruptProcessingException])
@pytest.mark.parametrize("same_patcher", [False, True])
def test_overlapping_hook_calls_keep_selection_and_cleanup_local(monkeypatch, route, failure, same_patcher):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = dinkster_inference.ops.manual_cast.Linear(12, 12)
            self.current_patcher = None

        def memory_required(self, *args, **kwargs):
            return 0

        def apply_model(self, x, timestep, transformer_options):
            output = dinkster_inference.ops.linear_input_act(self.projection, x.movedim(1, -1), None)
            if transformer_options.get("fail"):
                raise failure("cancelled or failed forward")
            return output.movedim(-1, 1)

    model = Model()
    weight = (torch.arange(144, dtype=torch.float32).reshape(12, 12) % 9 - 4) / 8
    bias = torch.arange(12, dtype=torch.float32) / 4
    model.load_state_dict({"projection.weight": weight, "projection.bias": bias})
    # Exercise the weight-direct fused route on CPU too: without local dispatch it
    # bypasses module forward and silently omits the selected LoRA.
    monkeypatch.setattr(dinkster_inference.ops, "_fp16_linear_wanted", lambda x: True)
    patchers = [dynamic_patcher(model, monkeypatch) for _ in range(3)]
    if same_patcher:
        patchers = [patchers[0]] * 3
    x = torch.arange(24, dtype=torch.float32).reshape(1, 12, 1, 2) / 13
    up = (torch.arange(36, dtype=torch.float64).reshape(12, 3) % 5 - 2) / 8
    down = (torch.arange(36, dtype=torch.float64).reshape(3, 12) % 7 - 3) / 4
    groups = [hook_group(p, {"projection.weight": LoRAAdapter(set(), (up, down, alpha, None, None, None))}, strength, 1.0)[0]
              for p, alpha, strength in zip(patchers[:2], (1.5, 4.5), (0.7, -0.4))] + [None]
    expected = []
    for alpha, strength in ((1.5, 0.7), (4.5, -0.4), (1.5, 0.0)):
        merged = weight + (up.float() @ down.float()) * (alpha / down.shape[0]) * strength
        expected.append(torch.nn.functional.linear(x.movedim(1, -1), merged, bias).movedim(-1, 1))
    entered = threading.Barrier(3)
    called = threading.Barrier(3)
    failed = threading.Event()
    retried = threading.Event()
    first_applied = threading.Event()
    second_applied = threading.Event()
    same_group_applied = threading.Event()
    same_group_checked = threading.Barrier(3)

    def run(index):
        patcher = patchers[index]
        pool = multigpu.MultiGPUThreadPool([CPU]) if route in ("worker", "multi_sampler") else None

        def forward(fail=False):
            if route.endswith("sampler"):
                options = {"transformer_options": {"sample_sigmas": torch.tensor([1.0, 0.0]), "fail": fail}}
                if route == "multi_sampler":
                    options.update(multigpu_clones={CPU: patcher}, multigpu_thread_pool=pool)
                return samplers.calc_cond_batch(
                    model, [[{"model_conds": {}, "hooks": groups[index], "uuid": str(index)}]],
                    x, torch.tensor([0.5]), options,
                )[0]
            return model.apply_model(x, None, {"fail": fail})

        try:
            with pytest.raises(failure) if index == 0 else contextlib.nullcontext():
                with memory_reservations.job():
                    patcher.pre_run()
                    if same_patcher:
                        if index:
                            assert same_group_applied.wait(10)
                        # Reusing the same conditioning in another job must apply it
                        # there, even when this patcher already selected it elsewhere.
                        patcher.apply_hooks(groups[0])
                        same_group_applied.set()
                        torch.testing.assert_close(model.apply_model(x, None, {}), expected[0], rtol=1e-5, atol=1e-5)
                        same_group_checked.wait(10)
                    if index:
                        assert first_applied.wait(10)
                    if index == 2:
                        assert second_applied.wait(10)
                    patcher.apply_hooks(groups[index])
                    (first_applied if index == 0 else second_applied).set()
                    entered.wait(10)
                    if route == "worker":
                        proceed = threading.Event()

                        def queued_forward():
                            assert proceed.wait(10)
                            return forward()

                        pool.submit(CPU, queued_forward)
                        # The submitted call keeps its selection even after the parent switches.
                        patcher.apply_hooks(None)
                        proceed.set()
                        output, error = pool.get_result(CPU)
                        assert error is None
                        patcher.apply_hooks(groups[index])
                    else:
                        output = forward()
                    torch.testing.assert_close(output, expected[index], rtol=1e-5, atol=1e-5)
                    assert "forward" not in model.projection.__dict__
                    assert model.projection.comfy_force_forward is False
                    weights = model.dynamic_hook_adapters.device_weights
                    called.wait(10)
                    if index == 0:
                        try:
                            forward(fail=True)
                        finally:
                            patcher.cleanup()
                            # Cleanup deselects, but resources live until the job ends.
                            assert weights
                    assert failed.wait(10)
                    if index == 1:
                        assert model.dynamic_hook_adapters.device_bytes() == (up.numel() + down.numel()) * 4
                    torch.testing.assert_close(forward(), expected[index], rtol=1e-5, atol=1e-5)
                    assert retried.wait(10)
                    torch.testing.assert_close(forward(), expected[index], rtol=1e-5, atol=1e-5)
                    patcher.cleanup()
            if index == 0:
                assert not weights
                failed.set()
                with memory_reservations.job():
                    patcher.pre_run()
                    patcher.apply_hooks(groups[index])
                    torch.testing.assert_close(forward(), expected[index], rtol=1e-5, atol=1e-5)
                    if route == "worker":
                        proceed.clear()
                        pool.submit(CPU, queued_forward)
                        weights = model.dynamic_hook_adapters.device_weights
                    patcher.cleanup()
                if route == "worker":
                    # The parent left its job, but the submitted invocation still owns it.
                    assert weights
                    proceed.set()
                    output, error = pool.get_result(CPU)
                    assert error is None
                    torch.testing.assert_close(output, expected[index], rtol=1e-5, atol=1e-5)
                    assert not weights
                retried.set()
        finally:
            if pool:
                pool.shutdown()

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(run, i) for i in range(3)]
        for future in futures:
            future.result(timeout=30)
    torch.testing.assert_close(model.apply_model(x, None, {}), expected[2])


def network():
    torch.manual_seed(7)
    ops = dinkster_inference.ops.manual_cast
    model = torch.nn.Sequential(ops.Linear(12, 20), torch.nn.GELU(), ops.Linear(20, 6))
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.5)
    model.model_loaded_weight_memory = 0
    return model


def lora(out_features, in_features, rank=3, alpha=1.5, dora_scale=None):
    up, down = torch.randn(out_features, rank), torch.randn(rank, in_features)
    return LoRAAdapter(set(), (up, down, alpha, None, dora_scale, None))


def dynamic_patcher(model, monkeypatch):
    monkeypatch.setattr(dinkster_inference.model_patcher.dinkster_aimdo.host_buffer, "HostBuffer", mock.MagicMock())
    # CPU construction reroutes to ModelPatcher, so build the dynamic patcher directly.
    patcher = object.__new__(dinkster_inference.model_patcher.ModelPatcherDynamic)
    dinkster_inference.model_patcher.ModelPatcher.__init__(patcher, model, CPU, CPU)
    dinkster_inference.model_patcher.ModelPatcherDynamic.__init__(patcher, model, CPU, CPU)
    return patcher


def hook_group(patcher, patches, strength_patch, keyframe_strength):
    hook = dinkster_inference.hooks.WeightHook()
    hook.hook_keyframe.add(dinkster_inference.hooks.HookKeyframe(strength=keyframe_strength))
    patcher.add_hook_patches(hook, patches, strength_patch=strength_patch)
    group = dinkster_inference.hooks.HookGroup()
    group.add(hook)
    return group, hook


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("scheduled", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("sliced", [False, True])
def test_model_carried_schedules_reach_branches_and_keep_regional_predictions(monkeypatch, reverse, scheduled, sliced):
    assert samplers.CFGGuider.supports_model_hooks is True

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = dinkster_inference.ops.manual_cast.Linear(1, 1, bias=False)
            self.projection.weight.data.fill_(2 ** 24)
            self.current_patcher = None
            self.model_sampling = SimpleNamespace(percent_to_sigma=lambda p: 10 * (1 - p))

        def apply_model(self, x, timestep, transformer_options):
            return self.projection(x.movedim(1, -1)).movedim(-1, 1)

        def memory_required(self, *args, **kwargs):
            return 0

    def weight_hook(value, scheduled=False):
        hook = hooks.WeightHook()
        hook.need_weight_init = False
        hook.weights = {"projection.weight": LoRAAdapter(set(), (
            torch.tensor([[float(value)]]), torch.ones(1, 1), 1.0, None, None, None))}
        if scheduled:
            for strength, start in ((0.0, 0.0), (1.0, 0.5)):
                hook.hook_keyframe.add(hooks.HookKeyframe(strength, start_percent=start, guarantee_steps=0))
        return hook

    model = Model()
    patcher = dynamic_patcher(model, monkeypatch)
    global_group = hooks.HookGroup()
    global_hooks = [weight_hook(-(2 ** 24), scheduled[0]), weight_hook(1, scheduled[1])]
    if sliced:
        global_hooks[1].weights = {("projection.weight", (0, 0, 1)): global_hooks[1].weights["projection.weight"]}
    for hook in reversed(global_hooks) if reverse else global_hooks:
        global_group.add(hook)
    patcher.set_attachments("model_hooks", global_group)
    branch = patcher.clone()
    branch.remove_attachments("model_hooks")
    assert patcher.get_attachment("model_hooks") is global_group
    region = hooks.HookGroup()
    regional_hook = weight_hook(4)
    region.add(regional_hook)
    mask = torch.tensor([[[0.25, 0.75]]])
    positive = [[None, {"hooks": region, "mask": mask}], [None, {"default": True}]]
    x = torch.tensor([[[[1.0, 2.0]]]])
    plain = x * (2 ** 24)
    active = x * (0 if reverse else 1)
    # At sigma 10 scheduled rows are off. A constant -2**24 cancels the base;
    # a constant +1 rounds away unless the cancellation has already happened.
    inactive = active if not any(scheduled) else plain if scheduled[0] else torch.zeros_like(x)

    class Guider(samplers.CFGGuider):
        def outer_sample(self, noise, latent_image, sampler, sigmas, *args, **kwargs):
            for conds in self.conds.values():
                for cond in conds:
                    if cond.get("hooks") is not None:
                        for hook in cond["hooks"].hooks:
                            hook.initialize_timesteps(model)
            patcher.pre_run()
            try:
                for sigma, global_prediction in ((10.0, inactive), (5.0, active)):
                    options = {**self.model_options, "transformer_options": {"sample_sigmas": sigmas}}
                    positive_out, negative_out, auxiliary_out = samplers.calc_cond_batch(
                        model, list(self.conds.values()), x, torch.tensor([sigma]), options)
                    regional_prediction = global_prediction + x * 4
                    expected = regional_prediction * mask + global_prediction * (1 - mask)
                    torch.testing.assert_close(positive_out, expected, rtol=0, atol=0)
                    torch.testing.assert_close(negative_out, global_prediction, rtol=0, atol=0)
                    torch.testing.assert_close(auxiliary_out, global_prediction, rtol=0, atol=0)
            finally:
                patcher.clean_hooks()
            return latent_image

    guider = Guider(patcher)
    guider.inner_set_conds({"positive": positive, "negative": [[None, {}]], "auxiliary": [[None, {}]]})
    assert guider.model_patcher is patcher
    for _ in range(2):
        guider.sample(x, x, None, torch.tensor([10.0, 5.0, 0.0]))
    assert all(hook.strength == (0.0 if is_scheduled else 1.0)
               for hook, is_scheduled in zip(global_hooks, scheduled))
    assert positive[0][1]["hooks"] is region and "hooks" not in positive[1][1]
    torch.testing.assert_close(model.apply_model(x, None, {}), plain, rtol=0, atol=0)


@pytest.mark.parametrize("half,start", [("gate_layer", 0), ("proj", 2)])
@pytest.mark.parametrize("registration", ["raw", "parsed", "registered"])
@pytest.mark.parametrize("reverse", [False, True])
def test_model_carried_qwen_output_slices_preserve_other_rows_and_cleanup(monkeypatch, half, start, registration, reverse):
    from dinkster_inference import lora as lora_loader, model_base

    class Model(model_base.QwenImage):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.model_config = SimpleNamespace(unet_config={})
            self.diffusion_model = torch.nn.Module()
            self.diffusion_model.block = torch.nn.Module()
            self.diffusion_model.block.img_mlp = torch.nn.Module()
            self.diffusion_model.block.img_mlp.gate_up = dinkster_inference.ops.manual_cast.Linear(2, 4, bias=False)
            self.current_patcher = None
            self.model_sampling = SimpleNamespace(percent_to_sigma=lambda p: 10 * (1 - p))

        def apply_model(self, x, timestep, transformer_options):
            return self.diffusion_model.block.img_mlp.gate_up(x[:, :2].movedim(1, -1)).movedim(-1, 1)

        def memory_required(self, *args, **kwargs):
            return 0

    model = Model()
    weight = model.diffusion_model.block.img_mlp.gate_up.weight
    weight.data.copy_(torch.tensor([[2., -1.], [3., 4.], [-5., 2.], [7., -3.]]))
    before, pointer, version = weight.detach().clone(), weight.data_ptr(), weight._version
    prefix = "block.img_mlp." + half
    up, down = torch.tensor([[1.], [-2.]]), torch.tensor([[3., -4.]])
    raw = {prefix + ".lora_up.weight": up, prefix + ".lora_down.weight": down}
    parsed = lora_loader.load_lora(raw, lora_loader.model_lora_keys_unet(model, {}))
    key = "diffusion_model.block.img_mlp.gate_up.weight"
    assert list(parsed) == [(key, (0, start, 2))]
    patcher = dynamic_patcher(model, monkeypatch)
    sliced = hooks.WeightHook()
    sliced.weights = raw if registration == "raw" else parsed
    sliced.need_weight_init = registration == "raw"
    for strength, percent in ((0., 0.), (1., .5), (-.5, .75)):
        sliced.hook_keyframe.add(hooks.HookKeyframe(strength, start_percent=percent, guarantee_steps=0))
    if registration == "registered":
        patcher.add_hook_patches(sliced, parsed)
    full = hooks.WeightHook()
    full.need_weight_init = False
    full_up, full_down = torch.tensor([[1.], [2.], [-1.], [3.]]), torch.tensor([[-.5, .25]])
    full.weights = {key: LoRAAdapter(set(), (full_up, full_down, 1., None, None, None))}
    group = hooks.HookGroup()
    for hook in ([sliced, full] if reverse else [full, sliced]):
        group.add(hook)
    patcher.set_attachments("model_hooks", group)
    guider = samplers.CFGGuider(patcher)
    guider.set_conds([[None, {}]], [[None, {}]])
    assert guider.model_patcher is patcher
    sampler_helpers.prepare_model_patcher(patcher, guider.original_conds, guider.model_options)
    # The sampler predicts four latent channels, while the fused fixture reads two.
    x = torch.tensor([[[[1., -2.]], [[3., .5]], [[9., -7.]], [[4., 8.]]]])
    inputs = x[:, :2].movedim(1, -1)
    plain = torch.nn.functional.linear(inputs, before).movedim(-1, 1)
    full_delta = torch.nn.functional.linear(inputs, full_up @ full_down).movedim(-1, 1)
    slice_delta = torch.nn.functional.linear(inputs, up @ down).movedim(-1, 1)
    patcher.pre_run()
    try:
        for _ in range(2):
            for hook in group.hooks:
                hook.initialize_timesteps(model)
            for sigma, strength in ((10., 0.), (5., 1.), (2.5, -.5)):
                expected = plain + full_delta
                expected[:, start:start + 2] += slice_delta * strength
                actual = samplers.calc_cond_batch(model, list(guider.original_conds.values()), x,
                    torch.tensor([sigma]), {**guider.model_options, "transformer_options": {
                        "sample_sigmas": torch.tensor([10., 5., 2.5, 0.])}})
                for output in actual:
                    torch.testing.assert_close(output, expected, rtol=0, atol=0)
                    other = slice(2, 4) if start == 0 else slice(0, 2)
                    assert torch.equal(output[:, other], (plain + full_delta)[:, other])
            original_h = LoRAAdapter.h

            def fail_slice(adapter, inputs, output):
                if adapter.weights[0].shape[0] == 2:
                    raise RuntimeError("failed sliced forward")
                return original_h(adapter, inputs, output)

            with monkeypatch.context() as failure:
                failure.setattr(LoRAAdapter, "h", fail_slice)
                with pytest.raises(RuntimeError, match="failed sliced forward"):
                    model.apply_model(x, None, {})
            assert next(iter(parsed.values())).weights[0] is up
            patcher.clean_hooks()
            assert torch.equal(model.apply_model(x, None, {}), plain)
    finally:
        patcher.clean_hooks()
    assert torch.equal(weight, before) and weight.data_ptr() == pointer and weight._version == version
    assert not model.dynamic_hook_adapters.device_weights


@pytest.mark.parametrize("model_carried", [False, True])
@pytest.mark.parametrize("route", ["single", "multi", "ulysses", "ring"])
def test_h3_refiner_hooks_follow_each_conditioning_and_current_strength(monkeypatch, model_carried, route):
    from dinkster_inference import model_base, utils
    from dinkster_inference.ldm.minimax import sequence_split
    from dinkster_inference.ldm.minimax.model import MiniMaxH3Model
    from dinkster_inference.weight_adapter.bypass import BypassInjectionManager

    torch.manual_seed(2374)
    model = model_base.MiniMaxH3.__new__(model_base.MiniMaxH3)
    torch.nn.Module.__init__(model)
    model.diffusion_model = MiniMaxH3Model(
        hidden_size=32, num_layers=2, token_refiner_num_layers=2,
        num_attention_heads=2, attention_head_dim=16, ffn_hidden_size=48,
        latents_dim=2, audio_latents_dim=3, text_dim=5, rope_inv_freq_len=2,
        timestep_input_dim=8, time_embed_hidden_size=16, time_embed_dim=16,
        dtype=torch.float32, device=CPU, operations=dinkster_inference.ops.manual_cast,
    )
    for name, parameter in model.named_parameters():
        if "norm" in name:
            torch.nn.init.ones_(parameter)
        else:
            torch.nn.init.normal_(parameter, std=0.1)
    model.requires_grad_(False)
    model.diffusion_model.rope.inv_freq.copy_(torch.tensor([1.0, 0.01]))
    model.concat_keys = ()
    model.current_patcher = None
    model.manual_cast_dtype = None
    model.memory_usage_factor = 1.0
    model.memory_usage_factor_conds = ()
    model.model_sampling = SimpleNamespace(
        percent_to_sigma=lambda percent: 1.0 - percent,
        calculate_input=lambda sigma, x: x,
        timestep=lambda sigma: sigma * 1000,
        calculate_denoised=lambda sigma, output, x: output,
    )
    noise, shapes = utils.pack_latents([torch.randn(1, 2, 1, 4, 6), torch.randn(1, 3, 2, 2)])
    model.latent_shapes = shapes
    raw = torch.randn(1, 3, 5)
    reference = copy.deepcopy(model)
    patches = {name + ".weight": lora(layer.out_features, layer.in_features)
               for name, layer in model.named_modules()
               if name.startswith("diffusion_model.token_refiner.") and isinstance(layer, torch.nn.Linear)}
    assert len(patches) == 8
    patcher = dynamic_patcher(model, monkeypatch)
    groups = []
    for strength in (0.7, -0.4):
        group, hook = hook_group(patcher, patches, strength, 0.0)
        for start, gain in ((0.25, 1.0), (0.5, 0.0), (0.75, -0.5)):
            hook.hook_keyframe.add(hooks.HookKeyframe(gain, start, guarantee_steps=0))
        groups.append(group)

    # The reference injects statically before preparing text, not through scheduled selection.
    def static_output(sigma, strengths):
        static_model = copy.deepcopy(reference)
        injections = []
        owner = dinkster_inference.model_patcher.ModelPatcher(static_model, CPU, CPU)
        for strength in strengths:
            if strength:
                manager = BypassInjectionManager()
                for key, adapter in patches.items():
                    manager.add_adapter(key, copy.deepcopy(adapter), strength)
                for injection in manager.create_injections(static_model):
                    injection.inject(owner)
                    injections.append(injection)
        try:
            conds = static_model.extra_conds(cross_attn=raw, device=CPU, latent_shapes=shapes)
            return static_model.apply_model(noise, sigma, **{k: c.cond for k, c in conds.items()})
        finally:
            for injection in reversed(injections):
                injection.eject(owner)

    pool = None
    options = patcher.model_options
    if route in ("ulysses", "ring"):
        def attention(q, k, v, scale=None):
            scores = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5 if scale is None else scale)
            output = scores.softmax(-1) @ v
            return output if route == "ulysses" else (output, scores.logsumexp(-1))

        patcher, _ = sequence_split.split_sequence(
            patcher, route, **({"attend": attention} if route == "ulysses" else {"partial": attention}))
        options = patcher.model_options
    if model_carried:
        patcher.set_attachments("model_hooks", groups[0])
    guider = samplers.CFGGuider(patcher)
    guider.set_conds([[raw, {} if model_carried else {"hooks": groups[0]}]], [[raw, {"hooks": groups[1]}]])
    assert guider.model_patcher is patcher
    conds = {role: [dict(entry) for entry in entries] for role, entries in guider.original_conds.items()}
    sampler_helpers.prepare_model_patcher(patcher, conds, options)
    if route != "single":
        devices = [CPU, torch.device("cpu:0")]
        pool = multigpu.MultiGPUThreadPool(devices)
        peer = dynamic_patcher(copy.deepcopy(reference), monkeypatch)
        peer.register_load_device(devices[1])
        peer.load_device = devices[1]
        peer.hook_patches = dinkster_inference.model_patcher.create_hook_patches_clone(patcher.hook_patches)
        options.update(multigpu_clones={CPU: patcher, devices[1]: peer}, multigpu_thread_pool=pool)
    options["transformer_options"]["sample_sigmas"] = torch.tensor([1.0, 0.7, 0.4, 0.1, 0.0])
    try:
        with memory_reservations.job():
            patcher.pre_run()
            if pool is not None:
                peer.pre_run()
            conds = samplers.process_conds(model, noise, conds, CPU, seed=2374, latent_shapes=shapes)
            for sigma, gain in ((1.0, 0.0), (0.7, 1.0), (0.4, 0.0), (0.1, -0.5)):
                timestep = torch.tensor([sigma])
                expected = [static_output(timestep, [0.7 * gain]), static_output(
                    timestep, [0.7 * gain, -0.4 * gain] if model_carried else [-0.4 * gain])]
                actual = samplers.calc_cond_batch(model, [conds["positive"], conds["negative"]], noise, timestep, options)
                for output, control in zip(actual, expected):
                    torch.testing.assert_close(output, control, rtol=2e-5, atol=2e-6)
                if gain:
                    assert not torch.allclose(expected[0], static_output(timestep, []), rtol=1e-4, atol=1e-5)
            patcher.cleanup()
            # Unaffected conditioning keeps precomputation; already-refined affected input must refuse.
            refined = model.extra_conds(cross_attn=raw, device=CPU)["c_crossattn"].cond
            assert refined.shape == (1, 3, 32)
            patcher.pre_run()
            for invalid in (None, refined, raw[0], raw.repeat(2, 1, 1), raw[..., :4]):
                with pytest.raises(ValueError, match="raw text"):
                    model.extra_conds(cross_attn=invalid, hooks=groups[0], device=CPU)
            block = model.diffusion_model.blocks[0].attn.qkv_proj
            block_group, _ = hook_group(patcher, {"diffusion_model.blocks.0.attn.qkv_proj.weight":
                                                 lora(block.out_features, block.in_features)}, 0.5, 1.0)
            unaffected = model.extra_conds(cross_attn=raw, hooks=block_group, device=CPU)["c_crossattn"].cond
            torch.testing.assert_close(unaffected, refined)
            # Projection hooks need the same deferral even without any refiner targets.
            patches = {"diffusion_model.condition_proj.weight": lora(32, 5)}
            projection_group, _ = hook_group(patcher, patches, 0.3, 1.0)
            projection_conds = model.extra_conds(cross_attn=raw, hooks=projection_group, device=CPU, latent_shapes=shapes)
            patcher.apply_hooks(projection_group)
            projected = model.apply_model(noise, timestep, **{k: c.cond for k, c in projection_conds.items()})
            torch.testing.assert_close(projected, static_output(timestep, [0.3]), rtol=2e-5, atol=2e-6)
    finally:
        if pool is not None:
            pool.shutdown()
            peer.cleanup()
        patcher.cleanup()


def test_hooks_match_patched_weights_and_leave_the_model_as_it_was(monkeypatch):
    model = network()
    patches = {"0.weight": lora(20, 12), "2.weight": lora(6, 20, rank=2, alpha=0.5)}
    x = torch.randn(4, 12)
    unhooked = model(x)
    weights = {k: v.clone() for k, v in model.state_dict().items()}

    reference_model = copy.deepcopy(model)
    reference = dinkster_inference.model_patcher.ModelPatcher(reference_model, CPU, CPU)
    # Without the keyframe machinery nothing drops cached patched weights when the strength changes.
    reference.set_hook_mode(dinkster_inference.hooks.EnumHookMode.MinVram)
    reference_group, reference_hook = hook_group(reference, patches, 0.8, 1.0)

    patcher = dynamic_patcher(model, monkeypatch)
    group, hook = hook_group(patcher, patches, 0.8, 1.0)

    for keyframe_strength in (1.0, 0.35, -0.6):
        for h in (hook, reference_hook):
            h.hook_keyframe.keyframes[0].strength = keyframe_strength
        reference.patch_hooks(None)
        reference.apply_hooks(reference_group)
        patcher.patch_hooks(None)
        patcher.apply_hooks(group)
        hooked = model(x)
        torch.testing.assert_close(hooked, reference_model(x), rtol=1e-5, atol=1e-5)
        assert (hooked - unhooked).abs().max() > 0.05
        assert all(torch.equal(v, weights[k]) for k, v in model.state_dict().items())

    hook.hook_keyframe.keyframes[0].strength = 0.0
    patcher.patch_hooks(None)
    patcher.apply_hooks(group)
    assert torch.equal(model(x), unhooked)

    patcher.apply_hooks(group)
    hook.hook_keyframe.keyframes[0].strength = 1.0
    patcher.patch_hooks(None)
    patcher.apply_hooks(group)
    assert not torch.equal(model(x), unhooked)
    # Another conditioning without hooks runs the unhooked model in between.
    patcher.apply_hooks(None)
    assert torch.equal(model(x), unhooked)
    patcher.apply_hooks(group)
    patcher.clean_hooks()
    assert torch.equal(model(x), unhooked)
    assert patcher.current_hooks is None
    assert not model.dynamic_hook_adapters.device_weights
    for layer in (model[0], model[2]):
        assert "forward" not in layer.__dict__ and layer.comfy_force_forward is False


@pytest.mark.parametrize("parent_fails", [False, True])
@pytest.mark.parametrize("inference_tensors", [False, True])
def test_adapter_matrix_reuse_keeps_scaling_mutation_and_retry_independent(monkeypatch, inference_tensors, parent_fails):
    model = torch.nn.Sequential(network()[0])
    # Small dyadic values keep strict equality independent of CPU reduction order.
    model.load_state_dict({
        "0.weight": (torch.arange(240, dtype=torch.float32).reshape(20, 12) % 9 - 4) / 8,
        "0.bias": torch.arange(20, dtype=torch.float32) / 4,
    })
    x = (torch.arange(48, dtype=torch.float32).reshape(4, 12) % 11 - 5) / 8
    plain = model(x)
    with torch.inference_mode(inference_tensors):
        up = (torch.arange(60, dtype=torch.float64).reshape(20, 3) % 5 - 2) / 8
        down = (torch.arange(36, dtype=torch.float64).reshape(3, 12) % 7 - 3) / 4
    first = LoRAAdapter(set(), (up, down, 1.5, None, None, None))
    second = LoRAAdapter(set(), (up, down, 4.5, None, None, None))
    manager = dinkster_inference.hook_bypass.HookAdapters()
    pair_bytes = (up.numel() + down.numel()) * 4

    def expected(alpha, strength):
        return plain + torch.nn.functional.linear(
            torch.nn.functional.linear(x, down.float()), up.float()
        ) * (alpha / 3 * strength)

    try:
        for adapter, strength in ((first, 0.75), (second, -0.25), (first, 0.5)):
            manager.remove()
            manager.apply(model, {"0.weight": [(strength, adapter, 1.0, None, None)]})
            torch.testing.assert_close(model(x), expected(adapter.weights[2], strength), rtol=0, atol=0)
            assert manager.device_bytes() == (0 if inference_tensors else pair_bytes)

        original_h = LoRAAdapter.h
        failed_adapters = []

        def fail(adapter, *args):
            failed_adapters.append(adapter)
            raise RuntimeError("injected adapter failure")

        monkeypatch.setattr(LoRAAdapter, "h", fail)
        with pytest.raises(RuntimeError, match="injected adapter failure"):
            model(x)
        assert failed_adapters.pop().weights is None
        monkeypatch.setattr(LoRAAdapter, "h", original_h)
        torch.testing.assert_close(model(x), expected(1.5, 0.5), rtol=0, atol=0)
        with torch.inference_mode(inference_tensors):
            up.add_(0.125)
        torch.testing.assert_close(model(x), expected(1.5, 0.5), rtol=0, atol=0)
        assert manager.device_bytes() == (0 if inference_tensors else pair_bytes)

        # The parent and a copied worker context can execute one selected adapter
        # together. Finishing one call must not clear the other's temporary weights.
        parent = threading.get_ident()
        worker_entered = threading.Event()
        parent_finished = threading.Event()

        def overlap(adapter, *args):
            if threading.get_ident() != parent:
                worker_entered.set()
                assert parent_finished.wait(10)
            elif parent_fails:
                failed_adapters.append(adapter)
                raise RuntimeError("injected overlapping adapter failure")
            return original_h(adapter, *args)

        monkeypatch.setattr(LoRAAdapter, "h", overlap)
        pool = multigpu.MultiGPUThreadPool([CPU])
        try:
            with memory_reservations.job():
                manager.apply(model, {"0.weight": [(0.5, first, 1.0, None, None)]})
                pool.submit(CPU, model, x)
                assert worker_entered.wait(10)
                try:
                    if parent_fails:
                        with pytest.raises(RuntimeError, match="injected overlapping adapter failure"):
                            model(x)
                        assert failed_adapters.pop().weights is None
                    else:
                        torch.testing.assert_close(model(x), expected(1.5, 0.5), rtol=0, atol=0)
                finally:
                    parent_finished.set()
                output, error = pool.get_result(CPU)
                assert error is None
                torch.testing.assert_close(output, expected(1.5, 0.5), rtol=0, atol=0)
                monkeypatch.setattr(LoRAAdapter, "h", original_h)
                torch.testing.assert_close(model(x), expected(1.5, 0.5), rtol=0, atol=0)
                assert manager.device_bytes() == (0 if inference_tensors else pair_bytes)
        finally:
            parent_finished.set()
            pool.shutdown()
    finally:
        manager.release()
    assert manager.device_bytes() == 0
    assert torch.equal(model(x), plain)
    assert first.weights[0] is up and second.weights[1] is down


@pytest.mark.parametrize("failure", [None, RuntimeError, dinkster_inference.model_management.InterruptProcessingException])
def test_removing_neighbor_selection_preserves_inflight_worker_and_retry(monkeypatch, failure):
    model = torch.nn.Sequential(network()[0])
    x = torch.arange(24, dtype=torch.float32).reshape(2, 12) / 16
    plain = model(x)
    sources = [lora(20, 12, alpha=alpha) for alpha in (1.5, 4.5)]
    strengths = (0.75, -0.25)
    expected = [plain + torch.nn.functional.linear(
        torch.nn.functional.linear(x, source.weights[1]), source.weights[0]
    ) * (source.weights[2] / 3 * strength) for source, strength in zip(sources, strengths)]
    patcher = dynamic_patcher(model, monkeypatch)
    groups = [hook_group(patcher, {"0.weight": source}, strength, 1.0)[0]
              for source, strength in zip(sources, strengths)]
    entered, resume = threading.Event(), threading.Event()
    parent = threading.get_ident()
    original_h = LoRAAdapter.h
    fail_next = failure is not None

    def overlap(adapter, *args):
        nonlocal fail_next
        if threading.get_ident() != parent:
            entered.set()
            assert resume.wait(10), "neighbor did not finish removal"
        elif fail_next:
            fail_next = False
            raise failure("neighbor adapter failed")
        return original_h(adapter, *args)

    def worker():
        torch.testing.assert_close(model(x), expected[0])
        # The copied selection remains usable after both parent contexts exit.
        torch.testing.assert_close(model(x), expected[0])
        patcher.cleanup()
        torch.testing.assert_close(model(x), plain)

    pool = multigpu.MultiGPUThreadPool([CPU])
    monkeypatch.setattr(LoRAAdapter, "h", overlap)
    try:
        with memory_reservations.job():
            patcher.pre_run()
            patcher.apply_hooks(groups[0])
            pool.submit(CPU, worker)
            assert entered.wait(10), "copied worker did not enter its adapter"
            first_weights = model.dynamic_hook_adapters.device_weights
            patcher.cleanup()
        assert first_weights
        with memory_reservations.job():
            patcher.pre_run()
            patcher.apply_hooks(groups[1])
            if failure is not None:
                with pytest.raises(failure, match="neighbor adapter failed"):
                    model(x)
            torch.testing.assert_close(model(x), expected[1])
            second_weights = model.dynamic_hook_adapters.device_weights
            patcher.cleanup()
            torch.testing.assert_close(model(x), plain)
        assert not second_weights
        assert first_weights
        torch.testing.assert_close(model(x), plain)
        resume.set()
        _, error = pool.get_result(CPU)
        assert error is None
        assert not first_weights
        torch.testing.assert_close(model(x), plain)
    finally:
        resume.set()
        pool.shutdown()


def test_only_plain_linear_loras_run_as_adapters(monkeypatch):
    model = network()
    model.conv = dinkster_inference.ops.manual_cast.Conv2d(4, 4, 1)
    patcher = dynamic_patcher(model, monkeypatch)

    def supported(key, patch, strength_model=1.0, offset=None):
        return dinkster_inference.hook_bypass.patch_reason(model, key, (1.0, patch, strength_model, offset, None)) is None

    assert supported("0.weight", lora(20, 12))
    assert not supported("0.weight", lora(20, 12, dora_scale=torch.ones(20, 1)))
    assert not supported("0.weight", ("diff", (torch.zeros(20, 12),)))
    assert not supported("0.weight", lora(20, 12), strength_model=0.5)
    assert not supported("0.weight", lora(20, 12), offset=(0, 0, 10))
    assert not supported("0.weight", lora(12, 20))
    assert not supported("0.bias", lora(20, 12))
    assert not supported("conv.weight", lora(4, 4))

    group, _ = hook_group(patcher, {"0.weight": ("diff", (torch.ones(20, 12),))}, 1.0, 1.0)
    with pytest.raises(RuntimeError, match="cannot run without patching weights"):
        patcher.apply_hooks(group)
    assert "forward" not in model[0].__dict__


@pytest.mark.parametrize("scope", list(hooks.EnumHookScope))
@pytest.mark.parametrize("preregister", [False, True])
@pytest.mark.parametrize("weight_first", [False, True])
def test_mixed_adapter_and_configuration_hooks_sample_once_and_restore(
    monkeypatch, scope, preregister, weight_first
):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = dinkster_inference.ops.manual_cast.Linear(12, 12)
            self.current_patcher = None

        def memory_required(self, *args, **kwargs):
            return 0

        def apply_model(self, x, timestep, transformer_options):
            output = self.projection(x.movedim(1, -1)).movedim(-1, 1)
            for transform in transformer_options.get("patches", {}).get("output", []):
                output = transform(output)
            return output

    model = Model()
    weight = (torch.arange(144, dtype=torch.float32).reshape(12, 12) % 9 - 4) / 8
    bias = torch.arange(12, dtype=torch.float32) / 4
    model.load_state_dict({"projection.weight": weight, "projection.bias": bias})
    patcher = dynamic_patcher(model, monkeypatch)
    up = (torch.arange(24, dtype=torch.float32).reshape(12, 2) % 5 - 2) / 8
    down = (torch.arange(24, dtype=torch.float32).reshape(2, 12) % 7 - 3) / 4
    adapter = LoRAAdapter(set(), (up, down, 1.0, None, None, None))
    weight_hook = hooks.WeightHook(strength_model=0.5)
    weight_hook.need_weight_init = False
    weight_hook.weights = {"projection.weight": adapter}
    if preregister:
        patcher.add_hook_patches(weight_hook, weight_hook.weights, strength_patch=0.5)

    def transform(output):
        return output * -0.5 + 1.5

    options_hook = hooks.TransformerOptionsHook(
        {"patches": {"output": [transform]}}, hook_scope=scope
    )
    additional = dinkster_inference.model_patcher.ModelPatcher(
        torch.nn.Linear(1, 1), CPU, CPU
    )
    group = hooks.HookGroup()
    for hook in (
        [weight_hook, options_hook] if weight_first else [options_hook, weight_hook]
    ):
        group.add(hook)
    group.add(hooks.AdditionalModelsHook([additional]))
    # Filtering is a production source of an explicit hooks=None entry.
    empty = {"negative": [{"hooks": hooks.HookGroup()}]}
    samplers.filter_registered_hooks_on_conds(empty, {"registered_hooks": group})
    guider = samplers.CFGGuider(patcher)
    guider.set_conds([[None, {"hooks": group}]], [[None, empty["negative"][0]]])
    assert guider.model_patcher is patcher
    sampler_helpers.prepare_model_patcher(
        patcher, guider.original_conds, guider.model_options
    )
    assert sampler_helpers.get_additional_models_from_model_options(
        guider.model_options
    ) == [additional]
    patcher.pre_run()
    x = (torch.arange(24, dtype=torch.float32) % 7 - 3).reshape(1, 12, 1, 2)
    plain = torch.nn.functional.linear(x.movedim(1, -1), weight, bias).movedim(-1, 1)
    merged = weight + (up @ down) * 0.25
    weighted = torch.nn.functional.linear(x.movedim(1, -1), merged, bias).movedim(-1, 1)
    for _ in range(3):
        positive, negative = samplers.calc_cond_batch(
            model,
            [guider.original_conds["positive"], guider.original_conds["negative"]],
            x,
            torch.tensor([0.5]),
            guider.model_options,
        )
        torch.testing.assert_close(positive, transform(weighted), rtol=0, atol=0)
        torch.testing.assert_close(
            negative,
            transform(plain) if scope == hooks.EnumHookScope.AllConditioning else plain,
            rtol=0,
            atol=0,
        )
        patcher.clean_hooks()
        torch.testing.assert_close(model.projection.weight, weight, rtol=0, atol=0)
        torch.testing.assert_close(model.projection.bias, bias, rtol=0, atol=0)
        torch.testing.assert_close(
            model.apply_model(x, None, {}), plain, rtol=0, atol=0
        )
        assert "forward" not in model.projection.__dict__
        assert not model.dynamic_hook_adapters.device_weights


def test_reused_guider_validates_source_after_configuration_delegation(monkeypatch):
    model = network()
    patcher = dynamic_patcher(model, monkeypatch)

    def factory(disable_dynamic=False):
        return dinkster_inference.model_patcher.ModelPatcher(copy.deepcopy(model), CPU, CPU)

    patcher.cached_patcher_init = (factory, ())

    class CustomOptionsHook(hooks.TransformerOptionsHook):
        pass

    custom = hooks.HookGroup()
    custom.add(CustomOptionsHook({}))
    guider = samplers.CFGGuider(patcher)
    guider.set_conds([[None, {}]], [[None, {"hooks": custom}]])
    delegate, previous = guider.model_patcher, guider.original_conds.copy()
    assert not delegate.is_dynamic()
    unsupported = hooks.WeightHook()
    unsupported.need_weight_init = False
    unsupported.weights = {"0.weight": ("diff", (torch.ones(20, 12),))}
    group = hooks.HookGroup()
    group.add(unsupported)
    with pytest.raises(ValueError, match="Unsupported scheduled bypass: 0.weight.*diff"):
        guider.set_conds([[None, {"hooks": group}]], [[None, {}]])
    assert guider.model_patcher is delegate
    assert guider.original_conds == previous

    supported = hooks.WeightHook()
    supported.need_weight_init = False
    supported.weights = {"0.weight": lora(20, 12)}
    supported_group = hooks.HookGroup()
    supported_group.add(supported)
    # Updating one role must still account for the retained custom-hook role.
    with pytest.raises(ValueError, match="Unsupported scheduled bypass: CustomOptionsHook"):
        guider.inner_set_conds({"positive": [[None, {"hooks": supported_group}]]})
    assert guider.model_patcher is delegate
    assert guider.original_conds == previous
    guider.set_conds([[None, {"hooks": supported_group}]], [[None, {}]])
    assert guider.model_patcher is patcher
    assert guider.original_conds["positive"][0]["hooks"] is supported_group

    # Ordinary CPU patching still accepts hooks that dynamic adapters cannot run.
    static_guider = samplers.CFGGuider(factory())
    static_guider.set_conds([[None, {"hooks": group}]], [[None, {}]])
    sampler_helpers.prepare_model_patcher(
        static_guider.model_patcher, static_guider.original_conds, static_guider.model_options
    )
    assert unsupported.hook_ref in static_guider.model_patcher.hook_patches


@pytest.mark.parametrize("location", ["direct", "previous_control"])
@pytest.mark.parametrize(
    "kind",
    [
        "supported",
        "diff",
        "dora",
        "conv",
        "registered_diff",
        "registered_scale",
        "restored_supported",
        "restored_diff",
        "custom",
        "incapable",
        "slice_bounds",
        "slice_shape",
        "slice_rank",
        "slice_axis",
        "slice_transform",
    ],
)
def test_mixed_group_routing_uses_actual_patcher_capabilities(
    monkeypatch, location, kind
):
    model = network()
    patcher = dynamic_patcher(model, monkeypatch)
    if kind == "incapable":

        class RoutingOnly(dinkster_inference.model_patcher.ModelPatcher):
            def is_dynamic(self):
                return True

            get_non_dynamic_delegate = dinkster_inference.model_patcher.ModelPatcherDynamic.get_non_dynamic_delegate

        patcher = RoutingOnly(model, CPU, CPU)
        patcher.non_dynamic_delegate_model = None

    def factory(disable_dynamic=False):
        raise AssertionError("scheduled bypass must not create a static delegate")

    patcher.cached_patcher_init = (factory, ())
    global_hook = hooks.WeightHook()
    global_hook.need_weight_init = False
    global_hook.weights = {"0.weight": lora(20, 12)}
    global_hook.hook_keyframe.add(hooks.HookKeyframe(0.0, guarantee_steps=0))
    global_hook.hook_keyframe.add(hooks.HookKeyframe(1.0, start_percent=0.5, guarantee_steps=0))
    global_group = hooks.HookGroup()
    global_group.add(global_hook)
    patcher.set_attachments("model_hooks", global_group)
    hook = hooks.WeightHook()
    hook.need_weight_init = False
    hook.weights = {"0.weight": lora(20, 12)}
    if kind == "diff":
        hook.weights = {"0.weight": ("diff", (torch.ones(20, 12),))}
    elif kind == "dora":
        hook.weights = {"0.weight": lora(20, 12, dora_scale=torch.ones(20))}
    elif kind == "conv":
        model.add_module("conv", dinkster_inference.ops.manual_cast.Conv2d(2, 3, 1))
        hook.weights = {"conv.weight": lora(3, 2)}
    elif kind == "registered_diff":
        patcher.add_hook_patches(hook, {"0.weight": ("diff", (torch.ones(20, 12),))})
    elif kind == "registered_scale":
        patcher.add_hook_patches(hook, hook.weights, strength_model=0.5)
    elif kind == "slice_bounds":
        hook.weights = {("0.weight", (0, 19, 2)): lora(2, 12)}
    elif kind == "slice_shape":
        hook.weights = {("0.weight", (0, 0, 10)): lora(20, 12)}
    elif kind == "slice_rank":
        adapter = lora(10, 12)
        adapter.weights = (adapter.weights[0][:, :1], *adapter.weights[1:])
        hook.weights = {("0.weight", (0, 0, 10)): adapter}
    elif kind == "slice_axis":
        hook.weights = {("0.weight", (1, 0, 2)): lora(2, 12)}
    elif kind == "slice_transform":
        hook.weights = {("0.weight", (0, 0, 2), lambda weight: weight): lora(2, 12)}
    mixed = hooks.HookGroup()
    mixed.add(hooks.TransformerOptionsHook({}))
    mixed.add(hook)
    mixed.add(hooks.AdditionalModelsHook([]))
    if kind in ("restored_supported", "restored_diff"):
        supported_weights = hook.weights
        diff_weights = {"0.weight": ("diff", (torch.ones(20, 12),))}
        hook.weights = (
            diff_weights if kind == "restored_supported" else supported_weights
        )
        sampler_helpers.prepare_model_patcher(
            patcher, {"positive": [{"hooks": mixed}]}, patcher.model_options
        )
        hook.weights = (
            supported_weights if kind == "restored_supported" else diff_weights
        )
    if kind == "custom":

        class CustomOptionsHook(hooks.TransformerOptionsHook):
            pass

        mixed.add(CustomOptionsHook({}))
    if location == "direct":
        options = {"hooks": mixed}
    else:
        control, previous = ControlBase(), ControlBase()
        control.previous_controlnet = previous
        previous.extra_hooks = mixed
        options = {"control": control, "hooks": None}
    guider = samplers.CFGGuider(patcher)
    if kind in ("supported", "restored_supported"):
        guider.set_conds([[None, {}]], [[None, options]])
        assert guider.model_patcher is patcher
    else:
        reasons = {
            "diff": "0.weight.*diff",
            "dora": "0.weight.*DoRA",
            "conv": "conv.weight.*linear",
            "registered_diff": "0.weight.*diff",
            "registered_scale": "0.weight.*scales",
            "restored_diff": "0.weight.*diff",
            "custom": "CustomOptionsHook",
            "incapable": "the patcher does not support",
            "slice_bounds": "0.weight.*slice.*width",
            "slice_shape": "0.weight.*shape",
            "slice_rank": "0.weight.*shape",
            "slice_axis": ".*output",
            "slice_transform": ".*transform",
        }
        patches, backup = patcher.hook_patches, patcher.hook_patches_backup
        with pytest.raises(ValueError, match="Unsupported scheduled bypass: " + reasons[kind]):
            guider.set_conds([[None, {}]], [[None, options]])
        assert guider.model_patcher is patcher
        assert guider.original_conds == {}
        assert patcher.hook_patches is patches and patcher.hook_patches_backup is backup
        assert patcher.non_dynamic_delegate_model is None
