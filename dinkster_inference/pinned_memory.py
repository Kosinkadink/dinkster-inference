import bisect
from contextlib import contextmanager

import dinkster_inference.model_management
import dinkster_inference.memory_management
import dinkster_inference.memory_reservations
import dinkster_inference.utils
import dinkster_aimdo.host_buffer
import dinkster_aimdo.torch
import torch

class PackedSourceUnavailable(RuntimeError):
    pass

@contextmanager
def reclaim_pin(entry):
    """Exclude staging readers without holding the ownership lock over native work."""
    with dinkster_inference.memory_reservations.LOCK:
        claimed = "pin" in entry and not entry.get("staging_readers", 0) and not entry.get("reclaiming", False)
        if claimed:
            entry["reclaiming"] = True
    yield claimed
    # An exception may leave the native registration or mapping unproven.
    if claimed:
        with dinkster_inference.memory_reservations.LOCK:
            entry.pop("reclaiming", None)

def flush_pin(module, module_pin):
    if module_pin.get("dirty", False):
        value = dinkster_inference.memory_management.interpret_gathered_like([module.weight], module_pin["pin"])[0]
        dinkster_inference.memory_management.write_tensor_file_slice(module.weight, value)
        module_pin["dirty"] = False

def _add_to_bucket(module, module_pin, buckets, size, priority):
    bucket = buckets.setdefault(size, [])
    entry = [-priority, 0, module]
    entry[1] = id(entry)
    bisect.insort(bucket, entry)
    module_pin["balancer_entry"] = entry

def _steal_pin(module, stack, buckets, size, priority, subset):
    if module._pin_state["writable"]:
        return False
    with dinkster_inference.memory_reservations.LOCK:
        bucket = buckets.get(size)
        if bucket is None:
            return False

        while bucket and bucket[-1][-1] is None:
            bucket.pop()
        if not bucket:
            del buckets[size]
            return False

        if priority <= -bucket[-1][0]:
            return False

        selected = bucket[-1]
        victim = selected[-1]
        victim_pin = victim._pins[subset]
    with reclaim_pin(victim_pin) as claimed:
        if not claimed:
            return False
        # The victim's pin may still be the source of a queued demand copy.
        # Reclamation intent excludes new staging claims while this wait runs.
        dinkster_inference.model_management.sync_all_offload_streams()
        with dinkster_inference.memory_reservations.LOCK:
            if (not bucket or bucket[-1] is not selected or victim._pins.get(subset) is not victim_pin
                    or victim_pin.get("staging_readers", 0) or "pin" not in victim_pin):
                return False
            bucket.pop()
            module_pin = module._pins[subset]
            module_pin["pin"] = victim_pin["pin"]
            module_pin["registered"] = victim_pin["registered"]
            module_pin["stack_index"] = victim_pin["stack_index"]
            stack_index = module_pin["stack_index"]
            stack[stack_index] = (module, stack[stack_index][1])

            victim_pin["registered"] = False
            del victim_pin["pin"]
            del victim_pin["stack_index"]
            del victim_pin["balancer_entry"]

            _add_to_bucket(module, module_pin, buckets, size, priority)
            return True

def get_pin(module, subset="weights", *, register=True):
    pins = module.__dict__.get("_pins")
    module_pin = None if pins is None else pins.get(subset)
    pin = None if module_pin is None else module_pin.get("pin")
    if pin is None or not register or module_pin["registered"] or dinkster_inference.model_management.DISABLE_PINNED_MEMORY:
        return pin

    _, _, stack_split, pinned_size, *_ = module._pin_state[subset]
    size = pin.nbytes
    dinkster_inference.model_management.ensure_pin_registerable(size)

    if torch.cuda.cudart().cudaHostRegister(pin.data_ptr(), size, 1) != 0:
        dinkster_inference.model_management.discard_cuda_async_error()
        return pin

    module_pin["registered"] = True
    stack_split[0] = max(stack_split[0], module_pin["stack_index"])
    dinkster_inference.model_management.TOTAL_PINNED_MEMORY += size
    pinned_size[0] += size
    return pin

def registered_packed_source(module, expected=None, *, acquire=False):
    """Inspect an existing complete packed source without registering or replacing it."""
    if dinkster_inference.model_management.DISABLE_PINNED_MEMORY:
        return None
    subsets = ("weights-fast",) if module._pin_state["fast_disk"] else ("weights", "weights-loaded")
    with dinkster_inference.memory_reservations.LOCK:
        pins = module.__dict__.get("_pins", {})
        for subset in subsets:
            entry = pins.get(subset, {})
            pin = entry.get("pin")
            if pin is None:
                continue
            if (entry.get("reclaiming", False) or not entry.get("registered", False) or pin.device.type != "cpu"
                    or pin.dtype != torch.uint8 or pin.dim() != 1 or not pin.is_contiguous()
                    or pin.nbytes != dinkster_inference.memory_management.vram_aligned_size([module.weight, module.bias])):
                return None
            if expected is not None and (subset != expected[0] or entry is not expected[1] or pin is not expected[2]):
                return None
            if acquire:
                # The reader keeps the model busy; the work of a patcher that has gone
                # is under way where it is refused.
                if not entry.get("staging_readers", 0):
                    if not dinkster_inference.memory_reservations.staging_reader(module._pin_state):
                        return None
                    entry["staging_pin_state"] = module._pin_state
                entry["staging_readers"] = entry.get("staging_readers", 0) + 1
            return subset, entry, pin
    return None

def pin_memory(module, subset="weights", size=None):
    pin_state = module._pin_state
    if dinkster_inference.model_management.DISABLE_PINNED_MEMORY:
        return

    pin = get_pin(module, subset)
    if pin is not None:
        return

    pins = module.__dict__.setdefault("_pins", {})
    module_pin = pins.setdefault(subset, {})
    hostbuf, stack, stack_split, pinned_size, counter, buckets = pin_state[subset]
    if size is None:
        size = dinkster_inference.memory_management.vram_aligned_size([ module.weight, module.bias ])
    if size == 0:
        return
    registerable_size = size
    loaded = subset.endswith("-loaded")
    fast = subset.endswith("-fast")
    priority = module_pin.get("balancer_priority")

    if priority is None:
        priority = dinkster_inference.utils.bit_reverse_range(counter[0], 16)
        counter[0] += 1
        module_pin["balancer_priority"] = priority

    dinkster_inference.memory_management.extra_ram_release(dinkster_inference.memory_management.RAM_CACHE_HEADROOM)
    if (not dinkster_inference.model_management.ensure_pin_budget(size, loaded=loaded) or
        not dinkster_inference.model_management.ensure_pin_registerable(registerable_size, evict_active=not fast)):
        return _steal_pin(module, stack, buckets, size, priority, subset)

    offset = hostbuf.size
    extended = False
    try:
        hostbuf.extend(size=size, register=False)
        extended = True
        pin = dinkster_aimdo.torch.hostbuf_to_tensor(hostbuf)[offset:offset + size]
        pin.untyped_storage()._comfy_hostbuf = hostbuf
        if torch.cuda.cudart().cudaHostRegister(pin.data_ptr(), size, 1) != 0:
            dinkster_inference.model_management.discard_cuda_async_error()
            dinkster_inference.model_management.free_registrations(size, evict_active=not fast)
            if torch.cuda.cudart().cudaHostRegister(pin.data_ptr(), size, 1) != 0:
                dinkster_inference.model_management.discard_cuda_async_error()
                del pin
                hostbuf.truncate(offset, do_unregister=False)
                return _steal_pin(module, stack, buckets, size, priority, subset)
    except RuntimeError:
        if extended:
            hostbuf.truncate(offset, do_unregister=False)
        return _steal_pin(module, stack, buckets, size, priority, subset)

    module_pin["pin"] = pin
    if pin_state["writable"]:
        module._pin_subset = subset
    stack.append((module, offset))
    module_pin["registered"] = True
    module_pin["stack_index"] = len(stack) - 1
    stack_split[0] = max(stack_split[0], module_pin["stack_index"])
    dinkster_inference.model_management.TOTAL_PINNED_MEMORY += size
    pinned_size[0] += size
    _add_to_bucket(module, module_pin, buckets, size, priority)
    return True
