"""Negative controls for the scratch record: what each defect it rules out does to a
weight that is still in use.

Every control runs one scenario twice, as implemented and with one defect installed, and
checks what a reader sees: the bytes of a weight it still holds, or whether the scratch
it holds is handed to another claimant. The defects are installed from outside, on the
functions the record is made of:

- early reuse: a release frees the stream while another reader remains;
- release after an unproven wait: a wait that fails, with the device's work not shown
  complete, gives the scratch back all the same;
- prefetched alias: a caller that does not give its cast back is handed the staged bytes
  where they are, not a copy.

With a defect installed the tests of scratch_hold_test.py that cover it fail as well.
"""

import pytest
import torch

import scratch_hold_test as suite
from scratch_hold_test import DEVICE, LAYERS, STREAMS, Missed, cast, in_another_thread, intact, staged, used

import dinkster_inference.model_management as mm
import dinkster_inference.model_prefetch
import dinkster_inference.ops as ops

# The suite's fixtures, under their names.
streams = suite.streams
failing_wait = suite.failing_wait
DEFECT = pytest.mark.parametrize("defect", [False, True], ids=["as implemented", "defect installed"])


def early_reuse(monkeypatch):
    """A release frees the stream whatever other readers the hold has."""
    release = mm.release_scratch

    def early(hold, reader, ordered=False):
        if hold is not None:
            with mm.SCRATCH_LOCK:
                for other in [key for key in hold.readers if key != id(reader)]:
                    del hold.readers[other]
        return release(hold, reader, ordered)

    monkeypatch.setattr(mm, "release_scratch", early)


def release_after_unproven_wait(monkeypatch):
    """A hold whose readers cannot be shown to have finished is freed, not kept."""
    monkeypatch.setattr(mm, "keep_scratch", lambda hold, error: None if hold is None else mm._free_scratch(hold))


def prefetched_alias(monkeypatch):
    """The copy a caller that gives nothing back is made of a staged weight is the staged
    bytes themselves."""
    monkeypatch.setattr(torch.Tensor, "clone", lambda self, *given, **named: self)


@STREAMS
@DEFECT
def test_a_reader_that_remains_keeps_its_bytes_when_another_reader_is_done(streams, monkeypatch, defect):
    if defect:
        early_reuse(monkeypatch)
    group = [Missed(1), Missed(2)]
    ops.cast_modules_with_vbar(group, None, DEVICE, None, False)
    kept = staged(group[0])
    mm.cleanup_cast_module(group[1])
    in_another_thread(lambda: [used(Missed(value)) for value in (3, 4, 5, 6)])
    assert intact(group[0], *kept) is (not defect)


@LAYERS
@STREAMS
@DEFECT
@pytest.mark.parametrize("proven", [False], ids=["completion unproven"])
def test_a_cast_whose_wait_failed_unproven_keeps_its_bytes_and_its_scratch(streams, layer, failing_wait, proven, monkeypatch, defect):
    # failing_wait records the quarantine without closing the device, so only the hold
    # stands between the cast's bytes and the next cast.
    if defect:
        release_after_unproven_wait(monkeypatch)
    made = layer(1)
    weight, bias, state = cast(made)
    stream = state[0]
    stream.fails = RuntimeError("wait failed")
    with pytest.raises(RuntimeError, match="wait failed"):
        ops.uncast_bias_weight(made, weight, bias, state)
    stream.fails = None
    probe = object()
    granted = mm.claim_scratch(stream, DEVICE, probe)
    mm.release_scratch(granted, probe)
    for value in (2, 3, 4):
        used(layer(value))
    assert (granted is not None) is defect
    assert intact(made, weight, bias) is (not defect)


@STREAMS
@DEFECT
def test_a_prefetched_weight_a_caller_keeps_outlives_the_group_and_later_casts(streams, monkeypatch, defect):
    if defect:
        prefetched_alias(monkeypatch)
    group = [Missed(1), Missed(2)]
    ops.cast_modules_with_vbar(group, None, DEVICE, None, False)
    kept = [ops.cast_bias_weight(module, dtype=torch.float32, device=DEVICE, bias_dtype=torch.float32, offloadable=False)
            for module in group]
    dinkster_inference.model_prefetch.cleanup_prefetched_modules(None, group)
    in_another_thread(lambda: [used(Missed(value)) for value in (3, 4, 5, 6)])
    assert all(intact(module, *pair) for module, pair in zip(group, kept)) is (not defect)


@STREAMS
def test_the_suite_fails_with_early_reuse(streams, monkeypatch):
    early_reuse(monkeypatch)
    with pytest.raises(AssertionError):
        suite.test_a_prefetched_group_keeps_its_scratch_until_its_last_module_is_cleaned_up(streams, monkeypatch)


@LAYERS
@STREAMS
@pytest.mark.parametrize("proven", [False], ids=["completion unproven"])
def test_the_suite_fails_with_release_after_an_unproven_wait(streams, layer, failing_wait, proven, monkeypatch):
    release_after_unproven_wait(monkeypatch)
    with pytest.raises((AssertionError, KeyError)):
        suite.test_scratch_whose_wait_fails_is_used_again_only_when_its_work_is_shown_complete(streams, layer, failing_wait, proven)


@STREAMS
def test_the_suite_fails_with_a_prefetched_alias(streams, monkeypatch):
    prefetched_alias(monkeypatch)
    with pytest.raises(AssertionError):
        suite.test_a_caller_that_keeps_a_prefetched_weight_gets_memory_of_its_own(streams)
