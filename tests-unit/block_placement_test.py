import contextvars

import pytest
import torch

from dinkster_inference.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import dinkster_inference.model_management as mm
from dinkster_inference import memory_reservations
from dinkster_inference.block_placement import (
    BlockPlacement, PlacementRefused, Span, _Family, plan_spans,
)
from dinkster_inference.multigpu import MultiGPUThreadPool

A, B, C = torch.device("cpu"), torch.device("cpu", 0), torch.device("cpu", 1)


def ranges(spans):
    return [(span.device, span.first, span.last) for span in spans]


def test_counts_are_used_as_given_and_carry_their_bytes():
    spans = plan_spans([10, 20, 30, 40, 50], [A, B], counts=(3, 2))
    assert spans == [Span(A, 0, 3, 60), Span(B, 3, 5, 90)]
    # A device without blocks has no span; the others keep their place in the order.
    assert ranges(plan_spans([10] * 4, [A, B, C], counts=(1, 0, 3))) == [(A, 0, 1), (C, 1, 4)]
    with pytest.raises(PlacementRefused, match="do not add up"):
        plan_spans([10] * 5, [A, B], counts=(3, 3))


def test_shares_cut_at_the_nearest_block_boundary_by_bytes():
    # Half of 150 bytes is 75: after three blocks 60 bytes, after four 100.
    assert ranges(plan_spans([10, 20, 30, 40, 50], [A, B], shares=(1, 1))) == [(A, 0, 3), (B, 3, 5)]
    # By count the same shares would cut after block two or three; by bytes the late blocks weigh more.
    assert ranges(plan_spans([10, 20, 30, 40, 50], [A, B], shares=(1, 4))) == [(A, 0, 2), (B, 2, 5)]


def test_a_forced_range_beyond_its_room_is_refused_with_the_shortfall():
    with pytest.raises(PlacementRefused, match=r"blocks 3 to 4 need 90 bytes on cpu:0, 15 more than its room"):
        plan_spans([10, 20, 30, 40, 50], [A, B], counts=(3, 2), room=(60, 75))
    assert ranges(plan_spans([10, 20, 30, 40, 50], [A, B], counts=(3, 2), room=(60, 90))) == [(A, 0, 3), (B, 3, 5)]


def test_room_alone_fills_the_first_devices_and_shares_a_shortage():
    sizes = [10] * 10
    assert ranges(plan_spans(sizes, [A, B], room=(100, 100))) == [(A, 0, 10)]
    assert ranges(plan_spans(sizes, [A, B], room=(35, 80))) == [(A, 0, 3), (B, 3, 10)]
    # 60 bytes of room for 100 bytes of blocks: each device takes 20 bytes beyond its room,
    # and no refusal. In proportion to room the cut would fall after block three.
    assert ranges(plan_spans(sizes, [A, B], room=(20, 40))) == [(A, 0, 4), (B, 4, 10)]
    assert ranges(plan_spans(sizes, [A, B], room=(0, 0))) == [(A, 0, 5), (B, 5, 10)]
    with pytest.raises(PlacementRefused, match="needs counts, shares or each device's room"):
        plan_spans(sizes, [A, B])


class Block(torch.nn.Module):
    def __init__(self, copy, name, index, log):
        super().__init__()
        self.where = (copy, name, index)
        self.log = log

    def forward(self, rows, scale, transformer_options):
        self.log.append(self.where)
        return rows * scale + self.where[2]


class Model(torch.nn.Module):
    def __init__(self, copy, log):
        super().__init__()
        self.first = torch.nn.ModuleList(Block(copy, "first", i, log) for i in range(2))
        self.second = torch.nn.ModuleList(Block(copy, "second", i, log) for i in range(4))

    def forward(self, rows, options):
        scale = torch.tensor(2.0)
        for blocks in (self.first, self.second):
            for block in blocks:
                rows = block(rows, scale, transformer_options=options)
        return rows


class Wrapped:
    def __init__(self, model):
        self.diffusion_model = model


class Patcher:
    """What a placement uses of a model patcher: its device and its object patches."""

    def __init__(self, device, model, vbar=None):
        self.load_device = device
        self.model = Wrapped(model)
        self.model.dynamic_vbars = {} if vbar is None else {device: vbar}
        self.object_patches = {}

    def add_object_patch(self, key, value):
        self.object_patches[key] = value

    def apply(self):
        for key, value in self.object_patches.items():
            _, name, index = key.split(".")
            getattr(self.model.diffusion_model, name)[int(index)] = value


def test_each_block_runs_on_the_copy_that_keeps_it_in_the_models_order():
    log = []
    plain = Model("plain", log)(torch.ones(3), {})
    log.clear()
    # Two lists numbered as one: the first device keeps 0-1 and the last block,
    # the others the middle, so the rows leave, hop between copies and return twice.
    spans = [Span(A, 0, 1, 0), Span(B, 1, 3, 0), Span(C, 3, 5, 0), Span(A, 5, 6, 0)]
    placement = BlockPlacement(_Family(("first", "second"), None), [2, 4], spans)
    patchers = {device: Patcher(device, Model(copy, log)) for device, copy in ((A, "a"), (B, "b"), (C, "c"))}
    for patcher in patchers.values():
        placement.patch(patcher)
        patcher.apply()
    pool = MultiGPUThreadPool([A, B, C])
    try:
        def sample(model, conds, x, timestep, options):
            return patchers[A].model.diffusion_model(x, options["transformer_options"])

        out = placement.calc_cond_batch(sample, None, [], torch.ones(3), None,
                                        {"multigpu_clones": patchers, "multigpu_thread_pool": pool})
    finally:
        pool.shutdown()
    assert torch.equal(out, plain)
    assert log == [("a", "first", 0), ("b", "first", 1), ("b", "second", 0), ("c", "second", 1), ("c", "second", 2),
                   ("a", "second", 3)]
    assert dict(placement.ran) == {B: 2, C: 2}


class Slot:
    """A device's VBAR as the report reads it: layers below the watermark page are kept."""

    PAGE = 32 << 20
    base_addr = 0

    def __init__(self, kept_layers):
        self.kept_layers = kept_layers

    def get_watermark(self):
        return self.kept_layers


def test_a_range_reports_what_its_device_keeps_and_what_it_is_sent_each_forward():
    spans = [Span(A, 0, 2, 160), Span(B, 2, 5, 240), Span(A, 5, 6, 80)]
    placement = BlockPlacement(_Family(("first", "second"), None), [2, 4], spans)
    assert [(span["resident_bytes"], span["streamed_bytes"]) for span in placement.describe()] == [(None, None)] * 3
    # Every block has one 80-byte layer with a place in its device's VBAR, in the model's
    # order, and after the blocks comes a layer outside them. The first device keeps one
    # layer and the second three. A range counts its own blocks only: of blocks 0 to 1
    # the first device is sent block 1, of its other range all of block 5, and of blocks
    # 2 to 4 the second keeps block 2 and is sent the other two.
    patchers, slots = {}, {}
    for device, kept in ((A, 1), (B, 3)):
        model, slots[device] = Model(str(device), []), Slot(kept)
        model.last = torch.nn.Linear(4, 4)
        for block in [*model.first, *model.second]:
            block.layer = torch.nn.Linear(4, 4)
        for position, layer in enumerate([*(block.layer for block in [*model.first, *model.second]), model.last]):
            layer._v = (slots[device], position * Slot.PAGE, 80)
        patchers[device] = Patcher(device, model, slots[device])
        placement.patch(patchers[device])
        patchers[device].apply()

    def report():
        pool = MultiGPUThreadPool([A, B])
        try:
            placement.calc_cond_batch(lambda model, conds, x, timestep, options: patchers[A].model.diffusion_model(x, options["transformer_options"]),
                                      None, [], torch.ones(3), None, {"multigpu_clones": patchers, "multigpu_thread_pool": pool})
        finally:
            pool.shutdown()
        return [(span["bytes"], span["resident_bytes"], span["streamed_bytes"]) for span in placement.describe()]

    assert report() == [(160, 80, 80), (240, 80, 160), (80, 0, 80)]
    assert placement.streamed_outside_at_most == 80
    # The second device comes to keep one layer more, and the next forward says so.
    slots[B].kept_layers = 4
    assert report() == [(160, 80, 80), (240, 160, 80), (80, 0, 80)]


def test_a_placed_forward_needs_the_copies_and_refuses_controls():
    placement = BlockPlacement(_Family(("first", "second"), None), [2, 4], [Span(A, 0, 3, 0), Span(B, 3, 6, 0)])
    with pytest.raises(PlacementRefused, match="holds no copy of the model on cpu:0"):
        placement.calc_cond_batch(None, None, [], None, None, {"multigpu_clones": {A: None}, "multigpu_thread_pool": object()})
    with pytest.raises(PlacementRefused, match="controls"):
        placement.calc_cond_batch(None, None, [[{"control": object()}]], None, None,
                                  {"multigpu_clones": {A: None, B: None}, "multigpu_thread_pool": object()})


def test_a_cut_by_room_plans_beside_another_jobs_reservation_and_states_its_share(monkeypatch):
    gib = 2 ** 30
    monkeypatch.setattr(mm, "get_free_memory", lambda device, torch_free_too=False: 10 * gib)
    monkeypatch.setattr(mm, "get_total_memory", lambda device=None, torch_total_too=False: 10 * gib)
    monkeypatch.setattr(mm, "minimum_inference_memory", lambda: 0)
    monkeypatch.setattr(mm, "current_loaded_models", [])
    monkeypatch.setattr(mm, "unload_model_and_clones", lambda model, all_devices: None)

    def copy(device, others=()):
        # What a sampling's preparation reads of a patcher: 2 GiB to run a forward, and of
        # 7 GiB of weights nothing loaded.
        patcher = Patcher(device, None)
        patcher.model.memory_required = lambda shape, cond_shapes: 2 * gib
        patcher.model_size = lambda: 7 * gib
        patcher.loaded_size = lambda: 0
        patcher.get_additional_models_with_key = lambda key: list(others)
        return patcher

    def sampling():
        # Six blocks of 1 GiB, and 1 GiB of weights outside them that stays on the first device.
        sizes = [gib] * 6
        placement = BlockPlacement(_Family(("first", "second"), None), [2, 4], plan_spans(sizes, [A, B], room=(6 * gib, 0)), sizes)
        model = copy(A, [copy(B)])
        with memory_reservations.job() as job:
            placement.prepare_sampling(lambda *args: None, model, [1, 4, 8, 8], {})
            return (ranges(placement.spans), dict(job.working),
                    {device: sum(kept.values()) for device, kept in job.weights.items()})

    # Alone, the first device keeps the model and the second reserves nothing.
    assert contextvars.Context().run(sampling) == ([(A, 0, 6)], {A: 2 * gib, B: 0}, {A: 7 * gib, B: 0})
    # Beside a job that reserved 6 of the first device's 10 GiB, 4 are left there: 2 to run
    # a forward, 1 for the weights outside the blocks, and one block.
    with memory_reservations.job() as other:
        other.place(working={A: 6 * gib})
        assert contextvars.Context().run(sampling) == (
            [(A, 0, 1), (B, 1, 6)], {A: 2 * gib, B: 2 * gib}, {A: 2 * gib, B: 5 * gib})
