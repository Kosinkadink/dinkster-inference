"""Exercise both real model forwards with two CPU ranks on the sampler's pool."""

import copy
from collections import Counter
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from dinkster_inference.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from dinkster_inference import model_prefetch, patcher_extension
from dinkster_inference.ldm.flux import sequence_split as flux
from dinkster_inference.ldm.flux.model import Flux
from dinkster_inference.ldm.minimax import sequence_split as h3
from dinkster_inference.ldm.minimax.model import MiniMaxH3Model
from dinkster_inference.model_patcher import ModelPatcher
from dinkster_inference.multigpu import MultiGPUThreadPool


def fixture(adapter):
    common = dict(hidden_size=32, dtype=torch.float32, device="cpu", operations=nn)
    if adapter is h3:
        model = MiniMaxH3Model(**common, num_layers=2, token_refiner_num_layers=2,
                               num_attention_heads=2, attention_head_dim=16, ffn_hidden_size=48,
                               latents_dim=2, audio_latents_dim=3, text_dim=5, rope_inv_freq_len=2,
                               timestep_input_dim=8, time_embed_hidden_size=16, time_embed_dim=16)
        model.rope.inv_freq.copy_(torch.tensor([1.0, 0.01]))
        return model, dict(x=[torch.randn(1, 2, 1, 4, 6), torch.randn(1, 3, 2, 2)],
                           timestep=torch.tensor([475.0]), context=torch.randn(1, 3, 5))
    model = Flux(**common, in_channels=2, out_channels=2, vec_in_dim=7, context_in_dim=5,
                 num_heads=2, mlp_ratio=2, depth=2, depth_single_blocks=2, axes_dim=[4, 6, 6],
                 theta=10000, patch_size=2, qkv_bias=True, guidance_embed=True, txt_ids_dims=[0])
    return model, dict(x=torch.randn(1, 2, 3, 6), timestep=torch.tensor([0.475]), context=torch.randn(1, 3, 5),
                       y=torch.randn(1, 7), guidance=torch.tensor([3.5]))


def test_named_ring_requires_only_missing_callbacks(monkeypatch):
    root = nn.Module()
    root.diffusion_model, _ = fixture(h3)
    cpu = torch.device("cpu")
    model = ModelPatcher(root, cpu, cpu)

    def bind(mode="ring", **kwargs):
        return h3.split_sequence(model, mode, **kwargs)[1]

    monkeypatch.setitem(sys.modules, "dinkster_kitchen", None)
    assert bind(partial=torch.add).update is None
    split = bind(kernel="bf16", partial=torch.add, update=torch.mul)
    assert (split.partial, split.update) == (torch.add, torch.mul)
    with pytest.raises(h3.SplitRefused, match="unknown Ring kernel"):
        bind(kernel="fp8", partial=torch.add, update=torch.mul)
    with pytest.raises(h3.SplitRefused, match="Ulysses"):
        bind("ulysses", kernel="bf16")
    with pytest.raises(h3.SplitRefused, match="Ring needs"):
        bind()
    with pytest.raises(h3.SplitRefused, match="dinkster_kitchen"):
        bind(kernel="bf16")

    kitchen = SimpleNamespace(ring_update=torch.mul)
    monkeypatch.setitem(sys.modules, "dinkster_kitchen", kitchen)
    assert bind(kernel="bf16", partial=torch.add).update is torch.mul
    with pytest.raises(h3.SplitRefused, match="ring_partial_bf16"):
        bind(kernel="bf16")
    kitchen.ring_partial_ck_int8 = torch.add
    kitchen.ring_update = None
    with pytest.raises(h3.SplitRefused, match="update"):
        bind(kernel="ck_int8")
    del kitchen.ring_update
    assert bind(kernel="ck_int8", update=torch.mul).partial is torch.add


@pytest.mark.parametrize("adapter", [h3, flux], ids=["h3", "flux"])
@pytest.mark.parametrize("mode", ["ulysses", "ring"])
@pytest.mark.parametrize("failure", ["first rank", "peer", "attention"])
@pytest.mark.parametrize("execution_route", ["ordinary", "streaming", "graph_fallback"])
@pytest.mark.parametrize("jobs", ["block", "group", "turns"])
def test_forward_after_worker_failure(adapter, mode, failure, execution_route, jobs, monkeypatch):
    devices = [torch.device("cpu"), torch.device("cpu:0")]
    pool = MultiGPUThreadPool(devices)
    errors = []
    queued = []
    make_queue = model_prefetch.make_prefetch_queue

    def transport(blocks, device, options):
        queued.append(str(device))
        return make_queue(blocks, device, options)

    monkeypatch.setattr(model_prefetch, "make_prefetch_queue", transport)

    @torch.inference_mode()
    def run():
        try:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(2374)
                model, inputs = fixture(adapter)
            model.requires_grad_(False)
            expected = model(**inputs, transformer_options={})
            clones = {}
            for device in devices:
                root = nn.Module()
                root.diffusion_model = model if not clones else copy.deepcopy(model)
                clones[device] = ModelPatcher(root, device, device)
            calls = []
            caller = threading.get_ident()
            fail_attention = failure == "attention"

            def kernel(q, k, v, scale=None):
                if fail_attention and threading.get_ident() != caller:
                    raise MemoryError("attention failed")
                calls.append(q.shape)
                scores = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5 if scale is None else scale)
                out = scores.softmax(-1) @ v
                return out if mode == "ulysses" else (out, scores.logsumexp(-1))

            updates = []

            def update(acc, mass, part, lse, step, out):
                updates.append(step)
                if not step:
                    acc.copy_(part)
                    mass.copy_(lse)
                else:
                    acc.lerp_(part, (lse - mass).sigmoid().transpose(1, 2).unsqueeze(-1))
                    mass.copy_(torch.logaddexp(mass, lse))
                    out.copy_(acc)

            route = {"attend": kernel} if mode == "ulysses" else {"partial": kernel, "update": update}
            if mode == "ring" and failure != "attention":
                name = "bf16" if failure == "peer" else "ck_int8"
                kitchen = SimpleNamespace(ring_update=update, **{"ring_partial_" + name: kernel})
                monkeypatch.setitem(sys.modules, "dinkster_kitchen", kitchen)
                route = {"kernel": name}
            patched, split = adapter.split_sequence(clones[devices[0]], mode, **route)
            options = {**patched.model_options, "multigpu_clones": clones, "multigpu_thread_pool": pool}
            options["transformer_options"]["wrappers"] = patched.wrappers
            options["transformer_options"]["prefetch_dynamic_vbars"] = True
            if jobs != "block":
                options["transformer_options"]["sequence_group_jobs"] = True
                options["transformer_options"]["sequence_rank_turns"] = jobs == "turns"
            if execution_route == "streaming":
                options["transformer_options"]["block_streaming"] = True
            elif execution_route == "graph_fallback":
                options["transformer_options"]["diffusion_graph_group_size"] = 3
            wrapper, = patcher_extension.get_all_wrappers(patcher_extension.WrappersMP.CALC_COND_BATCH, options, True)

            refiner = []

            def exact(func, *args, **kwargs):
                refiner.append(args[0].shape)
                return func(*args, **kwargs)

            if adapter is h3:
                options["transformer_options"]["optimized_attention_override"] = exact

            def forward(model, conds, x, t, opts):
                assert "multigpu_clones" not in opts
                return model(**inputs, transformer_options=opts["transformer_options"])

            def fail(*args):
                raise MemoryError(f"{failure} failed before attention")

            if not fail_attention:
                target = model if failure == "first rank" else clones[devices[1]].model.diffusion_model
                block = target.blocks[1] if adapter is h3 else target.single_blocks[1]
                hook = block.register_forward_pre_hook(fail)
            with pytest.raises(MemoryError, match=f"{failure} failed"):
                wrapper(forward, model, None, None, None, options)
            assert not split.ran
            if not fail_attention:
                hook.remove()
            fail_attention = False
            calls.clear()
            refiner.clear()
            updates.clear()
            queued.clear()
            actual = wrapper(forward, model, None, None, None, options)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
            count = (1 if adapter is h3 else 2) if adapter is h3 or execution_route == "streaming" else 0
            assert Counter(queued) == (Counter({str(device): count for device in devices}) if count else Counter())
            assert "_block_prefetch" not in options["transformer_options"]
            assert len(calls) == (2 if adapter is h3 else 4) * (2 if mode == "ulysses" else 4)
            assert len(updates) == (len(calls) if mode == "ring" else 0)
            assert len(refiner) == (2 if adapter is h3 else 0)
            counts = (7, 6) if adapter is h3 else (5, 4)
            assert split.ran == {(mode, ("cpu", "cpu:0"), counts): 1}
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(30)
    assert not thread.is_alive(), "a failed rank stranded its peer"
    pool.shutdown()
    if errors:
        raise errors[0]


@pytest.mark.parametrize("leaving", ["caller fails between blocks", "caller returns between blocks",
                                     "peer fails after its last attention"])
@pytest.mark.parametrize("turns", [False, True], ids=["at once", "in turns"])
def test_group_jobs_end_with_the_forward(leaving, turns, monkeypatch):
    devices = [torch.device("cpu"), torch.device("cpu:0")]
    pool = MultiGPUThreadPool(devices)
    outcome = []

    @torch.inference_mode()
    def run():
        try:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(2374)
                model, inputs = fixture(h3)
            model.requires_grad_(False)
            expected = model(**inputs, transformer_options={})
            clones = {}
            for device in devices:
                root = nn.Module()
                root.diffusion_model = model if not clones else copy.deepcopy(model)
                clones[device] = ModelPatcher(root, device, device)

            def kernel(q, k, v, scale=None):
                scores = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5 if scale is None else scale)
                return scores.softmax(-1) @ v, scores.logsumexp(-1)

            patched, split = h3.split_sequence(clones[devices[0]], "ring", partial=kernel)
            options = {**patched.model_options, "multigpu_clones": clones, "multigpu_thread_pool": pool}
            options["transformer_options"].update(wrappers=patched.wrappers, prefetch_dynamic_vbars=True,
                                                  sequence_group_jobs=True, sequence_rank_turns=turns)
            wrapper, = patcher_extension.get_all_wrappers(patcher_extension.WrappersMP.CALC_COND_BATCH, options, True)
            caller = threading.get_ident()
            failing = [True]

            def forward(model, conds, x, t, opts):
                try:
                    return model(**inputs, transformer_options=opts["transformer_options"])
                except MemoryError:
                    if leaving != "caller returns between blocks":
                        raise
                    return expected

            # What a peer has read of the forward's inputs, and who waited for it.
            waited = []

            class Read:
                def synchronize(self):
                    waited.append(threading.get_ident())

            monkeypatch.setattr(h3.sequence_split, "_written", lambda device: Read())
            pop = model_prefetch.prefetch_queue_pop

            def between(queue, device, module, *args, **kwargs):
                # The caller's own queue, after its first block and before its second.
                if threading.get_ident() == caller and module is model.blocks[1]:
                    assert waited == [caller], "the caller left its first block before the peer had read its inputs"
                    if failing[0] and leaving != "peer fails after its last attention":
                        raise MemoryError("failed between blocks")
                return pop(queue, device, module, *args, **kwargs)

            def late(*args):
                raise MemoryError("failed after attention")

            monkeypatch.setattr(model_prefetch, "prefetch_queue_pop", between)
            if leaving == "peer fails after its last attention":
                hook = clones[devices[1]].model.diffusion_model.blocks[-1].register_forward_hook(late)
            error, match = {"caller fails between blocks": (MemoryError, "between blocks"),
                            "caller returns between blocks": (h3.SplitRefused, "left a block group"),
                            "peer fails after its last attention": (MemoryError, "after attention")}[leaving]
            with pytest.raises(error, match=match):
                wrapper(forward, model, None, None, None, options)
            assert not split.ran
            failing[0] = False
            waited.clear()
            if leaving == "peer fails after its last attention":
                hook.remove()
            torch.testing.assert_close(wrapper(forward, model, None, None, None, options), expected, rtol=1e-5, atol=2e-6)
            assert split.ran == {("ring", ("cpu", "cpu:0"), (7, 6)): 1}
        except BaseException as error:
            outcome.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(30)
    assert not thread.is_alive(), "the forward's end stranded a peer in its group"
    pool.shutdown()
    if outcome:
        raise outcome[0]


@pytest.mark.parametrize("ranks, scheduling", [
    (3, {"sequence_group_jobs": True, "sequence_rank_turns": True}),
    (4, {}),
])
def test_ranks_in_turns_queue_one_at_a_time(ranks, scheduling):
    devices = [torch.device("cpu")] + [torch.device("cpu", i) for i in range(ranks - 1)]
    pool = MultiGPUThreadPool(devices)
    outcome = []

    @torch.inference_mode()
    def run():
        try:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(2374)
                model, inputs = fixture(h3)
            model.requires_grad_(False)
            expected = model(**inputs, transformer_options={})
            clones = {}
            for device in devices:
                root = nn.Module()
                root.diffusion_model = model if not clones else copy.deepcopy(model)
                clones[device] = ModelPatcher(root, device, device)
            # The threads inside a part kernel at once, and those that ever were.
            inside = set()
            most = [0]
            seen = set()

            def kernel(q, k, v, scale=None):
                inside.add(threading.get_ident())
                seen.add(threading.get_ident())
                most[0] = max(most[0], len(inside))
                # Long enough for a rank that queued at the same time to arrive.
                time.sleep(0.002)
                inside.discard(threading.get_ident())
                scores = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5 if scale is None else scale)
                return scores.softmax(-1) @ v, scores.logsumexp(-1)

            patched, split = h3.split_sequence(clones[devices[0]], "ring", partial=kernel)
            options = {**patched.model_options, "multigpu_clones": clones, "multigpu_thread_pool": pool}
            options["transformer_options"].update(wrappers=patched.wrappers, prefetch_dynamic_vbars=True, **scheduling)
            wrapper, = patcher_extension.get_all_wrappers(patcher_extension.WrappersMP.CALC_COND_BATCH, options, True)

            def forward(model, conds, x, t, opts):
                return model(**inputs, transformer_options=opts["transformer_options"])

            torch.testing.assert_close(wrapper(forward, model, None, None, None, options), expected, rtol=1e-5, atol=2e-6)
            assert len(seen) == ranks and most[0] == 1
        except BaseException as error:
            outcome.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(30)
    assert not thread.is_alive(), "a rank kept its turn while it waited for the others"
    pool.shutdown()
    if outcome:
        raise outcome[0]


PAGE = 32 << 20


class VBAR:
    base_addr = 4096

    def get_residency(self):
        return [1, 0, 3]


@pytest.mark.parametrize("layout, peer_jobs", [
    # A module of each of a rank's two blocks as (address, length) in a VBAR whose second page
    # is not on the device.
    ("no VBAR", 1),
    ("resident", 1),
    ("peer block ends in an absent page", 2),
    ("first rank's block starts in an absent page", 2),
    ("peer block past the VBAR's pages", 2),
    ("a weight of a peer's block on another device", 2),
])
def test_group_jobs_only_while_every_block_is_on_its_device(layout, peer_jobs):
    devices = [torch.device("cpu"), torch.device("cpu:0")]
    pool = MultiGPUThreadPool(devices)
    outcome = []

    @torch.inference_mode()
    def run():
        try:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(2374)
                model, inputs = fixture(h3)
            model.requires_grad_(False)
            expected = model(**inputs, transformer_options={})
            clones = {}
            for device in devices:
                root = nn.Module()
                root.diffusion_model = model if not clones else copy.deepcopy(model)
                clones[device] = ModelPatcher(root, device, device)
            first, peer = (patcher.model.diffusion_model.blocks for patcher in clones.values())
            spans = {
                "resident": ([(0, PAGE), (2 * PAGE, PAGE)], [(0, 1), (PAGE - 1, 1)]),
                "peer block ends in an absent page": ([(0, PAGE), (2 * PAGE, PAGE)], [(0, 1), (PAGE - 1, 2)]),
                "first rank's block starts in an absent page": ([(0, PAGE), (2 * PAGE - 1, PAGE)], [(0, 1), (0, 1)]),
                "peer block past the VBAR's pages": ([(0, PAGE), (2 * PAGE, PAGE)], [(0, 1), (2 * PAGE, PAGE + 1)]),
            }
            if layout == "a weight of a peer's block on another device":
                peer[1].register_buffer("elsewhere", torch.empty(1, device="meta"), persistent=False)
            elif layout != "no VBAR":
                for blocks, rank_spans in zip((first, peer), spans[layout]):
                    vbar = VBAR()
                    for block, (address, length) in zip(blocks, rank_spans):
                        linear = next(module for module in block.modules() if isinstance(module, nn.Linear))
                        linear._v = (vbar, vbar.base_addr + address, length)

            def kernel(q, k, v, scale=None):
                scores = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5 if scale is None else scale)
                return scores.softmax(-1) @ v, scores.logsumexp(-1)

            patched, split = h3.split_sequence(clones[devices[0]], "ring", partial=kernel)
            options = {**patched.model_options, "multigpu_clones": clones, "multigpu_thread_pool": pool}
            options["transformer_options"].update(wrappers=patched.wrappers, prefetch_dynamic_vbars=True,
                                                  sequence_group_jobs=True)
            wrapper, = patcher_extension.get_all_wrappers(patcher_extension.WrappersMP.CALC_COND_BATCH, options, True)

            def forward(model, conds, x, t, opts):
                return model(**inputs, transformer_options=opts["transformer_options"])

            submitted = []
            submit = pool.submit

            def counting(device, fn, *args, **kwargs):
                if fn is not threading.get_ident:
                    submitted.append(device)
                return submit(device, fn, *args, **kwargs)

            pool.submit = counting
            torch.testing.assert_close(wrapper(forward, model, None, None, None, options), expected, rtol=1e-5, atol=2e-6)
            assert submitted == [devices[1]] * peer_jobs
        except BaseException as error:
            outcome.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(30)
    assert not thread.is_alive()
    pool.shutdown()
    if outcome:
        raise outcome[0]
