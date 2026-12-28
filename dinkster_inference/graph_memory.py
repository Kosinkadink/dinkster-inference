"""Execution-owned graph resources and the casts their cleanup must release."""

import contextvars
import threading
import weakref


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
