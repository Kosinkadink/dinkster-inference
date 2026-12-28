"""Keep upstream test doubles from leaking into later execution scopes."""

import sys

import pytest

from dinkster_inference import graph_memory


@pytest.fixture(autouse=True)
def graph_resource_containers(monkeypatch):
    monkeypatch.setattr(graph_memory._THREAD, "graphs", graph_memory.GraphState(), raising=False)
    monkeypatch.setattr(graph_memory, "_QUARANTINED", [])
    monkeypatch.setattr(graph_memory.memory_reservations, "_QUARANTINED", {})
    monkeypatch.setattr(graph_memory.memory_reservations, "_PRIVATE_ALLOCATIONS", [], raising=False)
    prefetch = sys.modules.get("dinkster_inference.model_prefetch")
    if prefetch is not None:
        for name, resource in (("PREFETCH_QUEUES", "queues"), ("GRAPH_WARMED_MODULES", "warmed"),
                               ("GRAPH_CAPTURE_STREAMS", "streams"), ("MALLOC_GRAPHS", "allocations")):
            monkeypatch.setattr(prefetch, name, graph_memory.LocalResources(resource))
    management = sys.modules.get("dinkster_inference.model_management")
    if management is not None:
        monkeypatch.setattr(management, "PENDING_VBAR_CASTS", graph_memory.LocalResources("casts"))
        # A hold a test leaves behind is not another test's.
        for name in ("SCRATCH_HOLDS", "SCRATCH_COMPLETIONS", "RESET_READERS", "RESET_PINS"):
            monkeypatch.setattr(management, name, {})
