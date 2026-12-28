"""Execution-owned graph resources and the casts their cleanup must release."""

import contextvars
import threading
import weakref

import torch

from dinkster_inference import memory_reservations


# Failed completion is not permission to free storage. Keep these owners alive
# even when their worker exits; only process teardown releases an unproven owner.
_QUARANTINED = []
_QUARANTINE_LOCK = threading.RLock()


def quarantine(state, devices, error, modules=()):
    normalized = set()
    for device in devices:
        try:
            normalized.add(torch.device(device) if device is not None else None)
        except (TypeError, RuntimeError):
            normalized.add(None)
    devices = normalized
    with _QUARANTINE_LOCK:
        if state.resources.completion_error is None:
            state.resources.completion_error = error
        owned = [*modules, *state.graphs, *state.prefetches, *state.block_pins]
        for queue in state.queues:
            head = queue[0] if queue else None
            if isinstance(head, tuple) and len(head) == 2 and isinstance(head[1], tuple):
                owned.append(head[1][0])
                owned.extend(head[1][1] or ())
            staged = getattr(queue, "staged", None)
            if staged is not None:
                owned.append(staged[1][0])
                owned.extend(staged[1][1] or ())
        for module in owned:
            prefetch = state.prefetches.get(module) if hasattr(module, "__dict__") else None
            if prefetch is not None:
                prefetch["completion_error"] = error
        if not any(owner is state for owner, _, _, _ in _QUARANTINED):
            _QUARANTINED.append((state, frozenset(devices), error, [list(state.graphs.items()), owned]))
    # Admission and graph reuse share the device block, while this module keeps
    # strong ownership of jobless resources. Never nest the two owners' locks.
    memory_reservations.quarantine(devices, error)


def ensure_device_available(device):
    # Keep the ordinary compiled cast path free of Python locks. Dynamo guards
    # these containers and invalidates compiled calls when quarantine changes.
    if not _QUARANTINED and not memory_reservations._QUARANTINED:
        return
    if device is not None:
        device = torch.device(device)
    error = memory_reservations.quarantined(device)
    if error is not None:
        raise RuntimeError("device has resources with unproven completion; restart the process") from error
    with _QUARANTINE_LOCK:
        for _, devices, error, _ in _QUARANTINED:
            if not devices or any(other == device or other is None or device is None or
                                  (getattr(other, "type", None) == getattr(device, "type", None) == "cuda" and
                                   (other.index is None or device.index is None)) for other in devices):
                raise RuntimeError("device has resources with unproven completion; restart the process") from error


class GraphResources:
    def __init__(self):
        self.thread = threading.get_ident()
        self.warmed = weakref.WeakSet()
        self.streams = {}
        self.allocations = {}
        self.graphs = weakref.WeakKeyDictionary()
        self.malloc_graph_breaks = 0
        self.malloc_graph_rogues = 0
        self.malloc_graph_used = False
        self.completion_error = None


class GraphState:
    def __init__(self, resources=None):
        self.thread = threading.get_ident()
        self.job = None
        self.resources = resources if resources is not None else GraphResources()
        self.warmed = self.resources.warmed
        self.streams = self.resources.streams
        self.allocations = self.resources.allocations
        self.graphs = self.resources.graphs
        self.queues = []
        self.casts = {}
        self.prefetches = {}
        self.patches = {}
        self.block_pins = {}
        self.devices = set()
        self.closed = False


EXECUTION = contextvars.ContextVar("prefetch_execution", default=None)
_THREAD = threading.local()


def graph_state():
    state = EXECUTION.get()
    if state is None or state.closed or state.thread != threading.get_ident():
        state = getattr(_THREAD, "graphs", None)
        if state is None:
            state = _THREAD.graphs = GraphState()
    return state


class LocalResources:
    # Keep the existing container interface, but never share its contents between
    # executions (or between threads that have not opened an execution scope).
    def __init__(self, name):
        self.name = name

    def __getattr__(self, name):
        return getattr(getattr(graph_state(), self.name), name)

    def __iter__(self):
        return iter(getattr(graph_state(), self.name))

    def __len__(self):
        return len(getattr(graph_state(), self.name))

    def __contains__(self, key):
        return key in getattr(graph_state(), self.name)

    def __getitem__(self, key):
        return getattr(graph_state(), self.name)[key]

    def __setitem__(self, key, value):
        getattr(graph_state(), self.name)[key] = value

    def __eq__(self, other):
        return getattr(graph_state(), self.name) == other
