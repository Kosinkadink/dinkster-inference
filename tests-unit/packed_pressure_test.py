"""CPU checks of the diagnostic's exact-output and evidence acceptance contract."""

import copy

import pytest
import torch

from tools.check_packed_pressure import check_output, check_passes, packed_h2d_bytes


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_packed_diagnostic_requires_exact_demand_output(dtype):
    # Asymmetric values detect reordering; one ULP detects a tolerance-based gate.
    given = torch.tensor([[3, -2, 5]], dtype=dtype)
    weights = torch.tensor([[0.25, -0.5, 0.125], [-0.25, 0.75, 0.5]], dtype=dtype)
    demand = torch.nn.functional.linear(given, weights)
    expected = torch.tensor([[2.375, 0.25]], dtype=dtype)
    check_output(demand, expected)
    for wrong in (demand.flip(1), demand.to(torch.float64), demand.flatten(),
                  torch.nextafter(demand, torch.full_like(demand, float("inf"))),
                  torch.full_like(demand, float("nan"))):
        with pytest.raises(AssertionError):
            check_output(wrong, demand)
    with pytest.raises(AssertionError):
        check_output(torch.zeros_like(demand), torch.zeros_like(demand))


def test_packed_diagnostic_refuses_false_recovery_or_leaked_pressure():
    rows = [dict(phase="pressure", reason="scratch_busy", planned=0, packed_bytes=0,
                 private_bytes=192, readers_retained=False, leftovers=0, speculative_pin_calls=0),
            dict(phase="recovery", reason="staged", planned=2, packed_bytes=128,
                 private_bytes=0, readers_retained=True, leftovers=0, speculative_pin_calls=0)]
    check_passes(rows)
    for index, field, value in ((0, "reason", "staged"), (0, "planned", 1), (0, "packed_bytes", 64),
                                (0, "private_bytes", 0), (1, "reason", "scratch_busy"),
                                (1, "planned", 1), (1, "packed_bytes", 0), (1, "private_bytes", 32),
                                (1, "readers_retained", False), (0, "leftovers", 1),
                                (1, "leftovers", 1), (1, "speculative_pin_calls", 1)):
        wrong = copy.deepcopy(rows)
        wrong[index][field] = value
        with pytest.raises(AssertionError):
            check_passes(wrong)


def test_packed_diagnostic_requires_correlated_physical_h2d():
    events = [dict(cat="user_annotation", name="packed_pressure_packed_copy", pid=3, tid=7, ts=10, dur=5),
              dict(cat="cuda_runtime", pid=3, tid=7, ts=12, args={"correlation": 41}),
              dict(cat="gpu_memcpy", name="Memcpy HtoD", ts=80, args={"correlation": 41, "bytes": 128}),
              dict(cat="gpu_memcpy", name="Memcpy HtoD", ts=11, args={"correlation": 42, "bytes": 256}),
              dict(cat="gpu_memcpy", name="Memcpy DtoH", ts=90, args={"correlation": 41, "bytes": 512})]
    assert packed_h2d_bytes(events) == 128
    # CPU-time overlap and a launch on another thread are not device evidence.
    events[1]["tid"] = 8
    assert packed_h2d_bytes(events) == 0
