"""Cooperative cancellation scoped to the caller's sampling invocation."""

from contextlib import contextmanager
from contextvars import ContextVar


_cancelled = ContextVar("sampling_cancelled", default=None)


@contextmanager
def use_cancellation(cancelled):
    """Use the caller's cancellation predicate until this scope exits."""
    token = _cancelled.set(cancelled)
    try:
        yield
    finally:
        _cancelled.reset(token)


def check_cancelled():
    cancelled = _cancelled.get()
    if cancelled is not None and cancelled():
        raise InterruptedError("sampling cancelled")
