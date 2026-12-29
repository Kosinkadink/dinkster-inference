"""Lets a CUDA allocation page out a writable weight.

ComfyUI saves the device copy of an `ops.WritableWeight` from a Python callback that the
offloader calls before it unmaps one of the weight's pages. The offloader cannot call it
when the page is taken to make room for a CUDA allocation: PyTorch's allocator lock is held
there, and Python entered on that thread can wait forever for the GIL or for that lock. So
this module also registers with the offloader every device copy that is the only current
one, and the offloader then saves it itself: into the weight's RAM pin when it has one, into
its backing file otherwise. Everywhere else the callback still does the saving.

The bookkeeping hangs on the two attributes ComfyUI already maintains:
- `_v_signature`: set when the device copy becomes current (register), reset when it stops
  being current (withdraw). Reading it asks the offloader first, so a weight the offloader
  saved reads as having no signature, and its pin, if that is where it went, is marked dirty.
- `_pin_subset`: set when a pin is created for the weight (save there from now on).
`release_pin()` and `discard()` cover the two places that bypass them. Pin eviction
holds the module's lock through the redirect, flush and free, so another registration
cannot select its destination while that destination is being destroyed.
"""
import contextlib
import logging
import threading
import weakref

import dinkster_inference.memory_management
import dinkster_inference.ops


_LOCKS = weakref.WeakKeyDictionary()
_LOCKS_LOCK = threading.Lock()


def lock(module):
    """Guards a writable weight's registration and the lifetime of its pin destination."""
    if not isinstance(module, dinkster_inference.ops.WritableWeight):
        return contextlib.nullcontext()
    # Keep locks out of module state so copying a module does not copy an unpicklable lock.
    with _LOCKS_LOCK:
        held = _LOCKS.get(module)
        if held is None:
            held = _LOCKS[module] = threading.RLock()
        return held


def _withdraw(module):
    registered = module.__dict__.get("_v_writeback")
    if registered is not None:
        registered[0].clear_writeback(registered[1])
        module.__dict__["_v_writeback"] = None


def _register(module, without=None):
    """Registers the device copy, to be saved to the RAM pin if there is one, else to the file."""
    vbar, address, length = module.__dict__["_v"]
    registered = module.__dict__.get("_v_writeback")
    if registered is not None and (registered[0] is not vbar or registered[1] != address):
        _withdraw(module)
    weight, value = module.weight, module.__dict__.get("_v_weight")
    size = weight.numel() * weight.element_size()
    subset = module.__dict__.get("_pin_subset")
    pin = None if subset is None or subset == without else module._pins.get(subset, {}).get("pin")
    try:
        if value is None or value.dtype != weight.dtype or value.numel() != weight.numel() or value.data_ptr() != address:
            raise ValueError("The device copy is not the weight's own bytes")
        if pin is not None:
            destination = dinkster_inference.memory_management.interpret_gathered_like([weight], pin)[0]
            vbar.set_writeback(address, length, size, host_ptr=destination.data_ptr(), keep_alive=pin)
        else:
            subset = None
            info = getattr(weight.untyped_storage(), "_comfy_tensor_file_slice", None)
            if info is None or info.size != size or weight.storage_offset() != 0 or not weight.is_contiguous():
                raise ValueError("The weight has no exact file backing")
            vbar.set_writeback(address, length, size, file_obj=info.file_ref, file_offset=info.offset)
    except (ValueError, RuntimeError) as error:
        if module.__dict__.get("_v_writeback") is not None and _collect(module) is None:
            # A CUDA allocation took the weight's pages since they were last looked at, and
            # the offloader saved it where it was registered: no device copy is left.
            return
        # Only the callback can save this weight, so CUDA allocations must leave the VBAR alone.
        logging.warning("A writable weight keeps its model's pages from CUDA allocations: %s", error)
        vbar.set_writeback_complete(False)
        _withdraw(module)
        return
    module.__dict__["_v_writeback"] = (vbar, address, subset)


def _refresh(module, without=None):
    if module.__dict__.get("_v_signature") is not None and "_v" in module.__dict__:
        _register(module, without)
    else:
        _withdraw(module)


def _collect(module):
    """Learns of a save the offloader made. Returns the registration when it still stands."""
    registered = module.__dict__.get("_v_writeback")
    if registered is None or not registered[0].writeback_saved(registered[1]):
        return registered
    _withdraw(module)
    if "_v_signature" in module.__dict__:
        module.__dict__["_v_signature"] = None
    if registered[2] is not None:
        module._pins[registered[2]]["dirty"] = True
    return None


def _get_signature(module):
    with lock(module):
        _collect(module)
        try:
            return module.__dict__["_v_signature"]
        except KeyError:
            raise AttributeError("_v_signature") from None


def _set_signature(module, signature):
    with lock(module):
        _collect(module)
        module.__dict__["_v_signature"] = signature
        _refresh(module)


def _get_pin_subset(module):
    try:
        return module.__dict__["_pin_subset"]
    except KeyError:
        raise AttributeError("_pin_subset") from None


def _set_pin_subset(module, subset):
    with lock(module):
        module.__dict__["_pin_subset"] = subset
        if _collect(module) is not None:
            _refresh(module)


def release_pin(module, subset):
    """Redirects saves to the file. Hold lock(module) until the pin is flushed and freed."""
    if isinstance(module, dinkster_inference.ops.WritableWeight):
        with lock(module):
            registered = _collect(module)
            if registered is not None and registered[2] == subset:
                _refresh(module, without=subset)


def discard(modules):
    """Call before `_v` and `_v_signature` are removed from modules without being reset."""
    for module in modules:
        if isinstance(module, dinkster_inference.ops.WritableWeight):
            with lock(module):
                _collect(module)
                _withdraw(module)


dinkster_inference.ops.WritableWeight._v_signature = property(_get_signature, _set_signature)
dinkster_inference.ops.WritableWeight._pin_subset = property(_get_pin_subset, _set_pin_subset)
