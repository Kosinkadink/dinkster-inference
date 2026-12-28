"""Block placement beside the reservations of other jobs, and of the job itself when it
plans again: what a sampling's preparation may change, and when.

Uses the stand-ins of block_placement_test.py. Devices of 10 GiB, a model of six blocks of
1 GiB and 1 GiB of weights outside them, of which nothing is loaded.
"""
import contextlib
import contextvars
import sys
import threading
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import block_placement_test as fixtures  # noqa: E402
import dinkster_inference.model_management as mm  # noqa: E402
from dinkster_inference import memory_reservations  # noqa: E402
from dinkster_inference.block_placement import BlockPlacement, _Family, plan_spans  # noqa: E402

A, B = fixtures.A, fixtures.B
GIB = 2 ** 30


def world(monkeypatch, capacity=10 * GIB):
    monkeypatch.setattr(mm, "get_free_memory", lambda device, torch_free_too=False: capacity)
    monkeypatch.setattr(mm, "get_total_memory", lambda device=None, torch_total_too=False: capacity)
    monkeypatch.setattr(mm, "minimum_inference_memory", lambda: 0)
    monkeypatch.setattr(mm, "current_loaded_models", [])
    monkeypatch.setattr(mm, "get_all_torch_devices", lambda: [])

    def copy(device, others=()):
        patcher = fixtures.Patcher(device, None)
        patcher.working = 2 * GIB
        patcher.model.memory_required = lambda shape, cond_shapes: patcher.working
        patcher.model_size = lambda: 7 * GIB
        patcher.loaded_size = lambda: 0
        patcher.clone_base_uuid = patcher
        patcher.get_additional_models_with_key = lambda key: list(others)
        patcher.get_nested_additional_models = lambda: list(others)
        return patcher

    sizes = [GIB] * 6
    placement = BlockPlacement(_Family(("first", "second"), None), [2, 4], plan_spans(sizes, [A, B], room=(6 * GIB, 0)), sizes)
    return placement, copy(A, [copy(B)])


def share(placement, model):
    placement.prepare_sampling(lambda *args: None, model, [1, 4, 8, 8], {})


def stated(job):
    return ({device: amount // GIB for device, amount in job.working.items()},
            {device: sum(kept.values()) // GIB for device, kept in job.weights.items()})


def cut(placement, model):
    """The ranges in use, and the stand-in blocks of every copy."""
    return fixtures.ranges(placement.spans), [dict(patcher.object_patches) for patcher in (model, *model.get_nested_additional_models())]


@contextlib.contextmanager
def holding(placement, model):
    """A job that has shared for `model` and loaded nothing, open in a context of its own."""
    context = contextvars.Context()
    job = context.run(memory_reservations.job)
    context.run(job.__enter__)
    try:
        context.run(share, placement, model)
        yield
    finally:
        context.run(job.__exit__, None, None, None)


def in_a_job(function):
    def run():
        with memory_reservations.job() as job:
            function()
            return stated(job)
    return contextvars.Context().run(run)


def test_a_job_that_shares_again_for_more_working_memory_moves_a_block(monkeypatch):
    placement, model = world(monkeypatch)

    def runs_nothing_on():
        copies = [model, *model.get_nested_additional_models()]
        return memory_reservations.idle_devices([types.SimpleNamespace(model=copy, device=copy.load_device) for copy in copies])

    def sampling():
        with memory_reservations.job() as job:
            share(placement, model)
            first = stated(job), runs_nothing_on()
            model.working = 4 * GIB
            share(placement, model)
            return first, (stated(job), runs_nothing_on())

    (first, idle_first), (second, idle_second) = contextvars.Context().run(sampling)
    assert first == ({A: 2, B: 0}, {A: 7, B: 0})
    # The second device keeps no block and its copy runs nothing: the job says so, and a load
    # of the copies takes no working memory there. With a block to run it no longer does.
    assert (idle_first, idle_second) == ({B}, set())
    # 4 GiB to run a forward leave the first device room for five blocks beside the weights
    # outside them. The job states less of the model there than it did, and is admitted.
    assert fixtures.ranges(placement.spans) == [(A, 0, 5), (B, 5, 6)]
    assert second == ({A: 4, B: 4}, {A: 6, B: 1})


def test_a_cut_is_not_changed_under_a_job_that_shared_for_it_and_has_not_loaded(monkeypatch):
    placement, model = world(monkeypatch)
    with holding(placement, model):
        before = cut(placement, model)
        # The holder's share leaves the first device no room for the blocks, so another job
        # would cut otherwise. Nothing of the model is loaded, and it is in use all the same.
        with pytest.raises(memory_reservations.AdmissionRefused) as refused:
            in_a_job(lambda: share(placement, model))
        assert (refused.value.reason, refused.value.temporary) == (memory_reservations.MODEL_IN_USE, True)
        assert cut(placement, model) == before
    # Once the holder has ended the other job cuts as it would alone.
    in_a_job(lambda: share(placement, model))


@pytest.mark.parametrize("by_room", [False, True])
def test_another_job_uses_the_cut_of_a_job_that_shared_for_it(monkeypatch, by_room):
    # A cut the caller fixed on full devices, and a cut by room on devices with room for both
    # jobs' working memory beside the model: neither changes, and nothing is refused.
    placement, model = world(monkeypatch, 20 * GIB if by_room else 10 * GIB)
    if not by_room:
        placement.sizes = None
    with holding(placement, model):
        before = cut(placement, model)
        working, weights = in_a_job(lambda: placement.share(model, [1, 4, 8, 8], {}))
        assert cut(placement, model) == before
        # With room, the second job states the whole range, whose bytes the two share. On a
        # full device it states what is left, and stages the rest.
        assert (working[A], weights[A]) == ((2, 7) if by_room else (1, 0))


@pytest.mark.parametrize("serialized", [True, False])
def test_no_job_claims_a_model_between_the_check_and_the_new_cut(monkeypatch, serialized):
    """A job changes the cut of a model nobody holds. After its check, the unload, and
    before the cut is in place, a second job tries to claim the model. The claim waits for
    the cut. The control runs `share` outside the module's lock, and the claim gets in."""
    placement, model = world(monkeypatch)
    model.working = 4 * GIB
    unload = mm.unload_model_and_clones
    seen = {}

    def claim():
        with memory_reservations.job() as job:
            job.place(weights={model: 0})
            seen["cut_at_the_claim"] = fixtures.ranges(placement.spans)

    def checked(*args, **kwargs):
        unload(*args, **kwargs)
        seen["second"] = threading.Thread(target=contextvars.Context().run, args=(claim,))
        seen["second"].start()
        seen["second"].join(0.3)
        seen["claimed_before_the_cut"] = not seen["second"].is_alive()

    monkeypatch.setattr(mm, "unload_model_and_clones", checked)
    run = BlockPlacement.share if serialized else BlockPlacement.share.__wrapped__
    in_a_job(lambda: run(placement, model, [1, 4, 8, 8], {}))
    seen["second"].join()
    assert seen["claimed_before_the_cut"] == (not serialized)
    assert seen["cut_at_the_claim"] == ([(A, 0, 5), (B, 5, 6)] if serialized else [(A, 0, 6)])
