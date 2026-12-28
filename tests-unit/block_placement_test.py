import contextlib
import contextvars
from types import SimpleNamespace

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


GIB = 2 ** 30


@pytest.fixture
def world(monkeypatch):
    """Two devices with stated free memory and no loaded models. `unloads` lists the
    models `unload_model_and_clones` was called for."""
    world = SimpleNamespace(free={A: 10 * GIB, B: 10 * GIB}, unloads=[])
    monkeypatch.setattr(mm, "get_free_memory", lambda device, torch_free_too=False: world.free[device])
    monkeypatch.setattr(mm, "get_total_memory", lambda device=None, torch_total_too=False: world.free[device])
    monkeypatch.setattr(mm, "minimum_inference_memory", lambda: 0)
    monkeypatch.setattr(mm, "current_loaded_models", [])
    monkeypatch.setattr(mm, "unload_model_and_clones", lambda model, all_devices: world.unloads.append(model))
    return world


def placed_by_room():
    """A model of six 1 GiB blocks and 1 GiB of weights outside them, which stays on the
    first device, with a copy on a second device. A forward takes 2 GiB, nothing is
    loaded, and the cut is made by room when a sampling is prepared."""
    def copy(device, others=()):
        patcher = Patcher(device, None)
        patcher.model.memory_required = lambda shape, cond_shapes: 2 * GIB
        patcher.model_size = lambda: 7 * GIB
        patcher.loaded_size = lambda: 0
        patcher.get_additional_models_with_key = lambda key: list(others)
        patcher.get_nested_additional_models = lambda: list(others)
        return patcher

    sizes = [GIB] * 6
    placement = BlockPlacement(_Family(("first", "second"), None), [2, 4], plan_spans(sizes, [A, B], room=(6 * GIB, 0)), sizes)
    return placement, copy(A, [copy(B)])


def test_a_clone_made_before_the_cut_changed_takes_the_cut_in_use(world):
    placement, model = placed_by_room()
    # A clone, as a node makes one of the model it is handed: its own object patches, the same copies.
    clone = Patcher(A, None)
    vars(clone).update({**vars(model), "object_patches": dict(model.object_patches)})
    prepare = (lambda *args: None, [1, 4, 8, 8], {})
    placement.prepare_sampling(prepare[0], model, *prepare[1:])
    assert ranges(placement.spans) == [(A, 0, 6)] and model.object_patches == clone.object_patches == {}
    # With 4 GiB free on the first device, a sampling of the model moves five blocks away.
    world.free[A] = 4 * GIB
    placement.prepare_sampling(prepare[0], model, *prepare[1:])
    assert ranges(placement.spans) == [(A, 0, 1), (B, 1, 6)] and world.unloads == [model]
    assert sorted(model.object_patches) == [f"diffusion_model.{name}.{index}" for name, index in (
        ("first", 1), ("second", 0), ("second", 1), ("second", 2), ("second", 3))]
    # A sampling of the clone keeps that cut, and runs it: the same stand-ins, nothing unloaded again.
    placement.prepare_sampling(prepare[0], clone, *prepare[1:])
    assert ranges(placement.spans) == [(A, 0, 1), (B, 1, 6)] and world.unloads == [model]
    assert clone.object_patches == model.object_patches


def prepared(placement, model, job):
    """A sampling prepared inside `job`: the cut, what the job reserved, and the devices
    whose copy it said runs nothing."""
    placement.prepare_sampling(lambda *args: None, model, [1, 4, 8, 8], {})
    return (ranges(placement.spans), dict(job.working), {device: sum(kept.values()) for device, kept in job.weights.items()},
            {device for device, models in job.idle.items() if len(models)})


def in_a_job_of_its_own(placement, model):
    def sampling():
        with memory_reservations.job() as job:
            try:
                return prepared(placement, model, job)
            except memory_reservations.AdmissionRefused as refused:
                return refused, dict(job.working), {device: dict(kept) for device, kept in job.weights.items()}, len(job.models)

    return contextvars.Context().run(sampling)


@contextlib.contextmanager
def another_job(working):
    """A job of a context of its own that reserved `working`, open until the block is left."""
    context, opened = contextvars.Context(), memory_reservations.job()
    job = context.run(opened.__enter__)
    try:
        job.place(working=working)
        yield job
    finally:
        context.run(opened.__exit__, None, None, None)


def test_a_cut_by_room_plans_beside_another_jobs_reservation_and_states_its_share(world):
    # Alone, the first device keeps the model, and the second reserves nothing: its copy
    # runs nothing, so a load takes no working memory there.
    assert in_a_job_of_its_own(*placed_by_room()) == ([(A, 0, 6)], {A: 2 * GIB, B: 0}, {A: 7 * GIB, B: 0}, {B})
    # Beside a job that reserved 6 of the first device's 10 GiB, 4 are left there: 2 to run
    # a forward, 1 for the weights outside the blocks, and one block.
    with another_job({A: 6 * GIB}):
        assert in_a_job_of_its_own(*placed_by_room()) == (
            [(A, 0, 1), (B, 1, 6)], {A: 2 * GIB, B: 2 * GIB}, {A: 2 * GIB, B: 5 * GIB}, set())


def test_a_refused_cut_changes_nothing_and_is_admitted_when_the_other_job_ends(world):
    placement, model = placed_by_room()
    patches = dict(model.object_patches)
    with another_job({A: 9 * GIB}) as other:
        # 1 of the first device's 10 GiB is left. By room every block would go to the
        # second device, but the first still runs the weights outside the blocks and has
        # no room for a forward: the whole cut is refused, on both devices.
        refused, working, weights, models = in_a_job_of_its_own(placement, model)
        assert (refused.reason, refused.device, refused.temporary) == (memory_reservations.PLACEMENT, A, True)
        assert (refused.requested, refused.available) == (2 * GIB, 1 * GIB)
        assert (working, weights, models) == ({}, {}, 0)
        assert (ranges(placement.spans), placement.room, world.unloads, model.object_patches) == ([(A, 0, 6)], None, [], patches)
        assert dict(other.working) == {A: 9 * GIB}
    # The same request once that job has ended.
    assert in_a_job_of_its_own(placement, model) == ([(A, 0, 6)], {A: 2 * GIB, B: 0}, {A: 7 * GIB, B: 0}, {B})


def test_a_job_refused_a_new_cut_keeps_its_first_cut_and_share_and_is_admitted_on_retry(world):
    world.free[B] = 12 * GIB
    placement, model = placed_by_room()
    # One job over three samplings, in a context of its own.
    context, opened = contextvars.Context(), memory_reservations.job()
    job = context.run(opened.__enter__)
    try:
        with another_job({A: 6 * GIB}):
            # Beside a job that left the first device 4 GiB, one block stays there.
            first = context.run(prepared, placement, model, job)
            assert first == ([(A, 0, 1), (B, 1, 6)], {A: 2 * GIB, B: 2 * GIB}, {A: 2 * GIB, B: 5 * GIB}, set())
            room, patches, unloads = list(placement.room), dict(model.object_patches), list(world.unloads)
            # The same job prepares a forward that takes 5 GiB. By room every block would now
            # go to the second device, but the first has 4 GiB for a forward that it still
            # runs: the new cut is refused whole.
            model.model.memory_required = lambda shape, cond_shapes: 5 * GIB
            with pytest.raises(memory_reservations.AdmissionRefused) as refused:
                context.run(prepared, placement, model, job)
            assert (refused.value.reason, refused.value.device) == (memory_reservations.PLACEMENT, A)
            assert (refused.value.requested, refused.value.available) == (5 * GIB, 4 * GIB)
            # The cut, the stand-ins and what the job reserved are those of the first sampling.
            assert (ranges(placement.spans), placement.room, world.unloads, model.object_patches) == (first[0], room, unloads, patches)
            assert (dict(job.working), {device: sum(kept.values()) for device, kept in job.weights.items()}) == first[1:3]
        # The same request once that job has ended: the first device has room for its block,
        # and the cut the job already has is admitted for the larger forward.
        assert context.run(prepared, placement, model, job) == (
            [(A, 0, 1), (B, 1, 6)], {A: 5 * GIB, B: 5 * GIB}, {A: 2 * GIB, B: 5 * GIB}, set())
        assert (world.unloads, model.object_patches) == (unloads, patches)
    finally:
        context.run(opened.__exit__, None, None, None)


def test_a_cut_another_job_runs_stays_until_that_job_ends(world):
    world.free[A] = 16 * GIB
    placement, model = placed_by_room()
    with another_job({A: 5 * GIB}) as third:
        with memory_reservations.job() as running:
            # The first job cuts while the first device has room and keeps the whole model
            # there: with the third job's 5 GiB, 14 of its 16 GiB are reserved.
            assert prepared(placement, model, running)[0] == [(A, 0, 6)]
            # A second sampling finds 2 GiB there. By room its blocks would all go to the
            # second device, but the first job runs the model as it is cut: the cut stays,
            # nothing is unloaded, and the sampling stages the weights the first device runs.
            assert in_a_job_of_its_own(placement, model) == ([(A, 0, 6)], {A: 2 * GIB, B: 0}, {A: 0, B: 0}, {B})
            assert world.unloads == []
        # The first job has ended and the third takes what it had reserved: the same
        # sampling now moves the blocks.
        third.place(working={A: 14 * GIB})
        assert in_a_job_of_its_own(placement, model) == ([(B, 0, 6)], {A: 2 * GIB, B: 2 * GIB}, {A: 0, B: 6 * GIB}, set())
        assert world.unloads == [model]
