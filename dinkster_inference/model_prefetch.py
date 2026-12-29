import logging
import contextlib
import sys
import threading
import warnings
import weakref
from types import GetSetDescriptorType

import comfy_kitchen as ck
import torch

import dinkster_aimdo.malloc_graph
import dinkster_aimdo.model_vbar
import dinkster_aimdo.torch
from dinkster_inference.cli_args import args, PerformanceFeature
import dinkster_inference.memory_management
import dinkster_inference.memory_reservations
import dinkster_inference.model_management
import dinkster_inference.ops
from dinkster_inference.quant_ops import QuantizedTensor
from dinkster_inference.graph_memory import EXECUTION as _EXECUTION, GraphResources as _GraphResources, GraphState as _GraphState, LocalResources, graph_state as _graph_state, ensure_device_available


PREFETCH_QUEUES = LocalResources("queues")
GRAPH_WARMED_MODULES = LocalResources("warmed")
GRAPH_CAPTURE_STREAMS = LocalResources("streams")
MALLOC_GRAPHS = LocalResources("allocations")
DIFFUSION_GRAPHS_WARNED = False

@contextlib.contextmanager
def graph_execution():
    """Own invocation pins and recording inside a job's graph lifetime.

    Nonnested calls on the same job and worker reuse inactive recorders and graphs.
    Without a memory job, resources end with the outermost invocation. Capture
    allocations use the caller's working reservation, not another pool.
    """
    current = _EXECUTION.get()
    thread = threading.get_ident()
    job = dinkster_inference.memory_reservations.current()
    if current is not None and not current.closed and current.thread == thread and current.job is job:
        yield
        return
    resources = None
    if job is not None:
        with dinkster_inference.memory_reservations.LOCK:
            if not hasattr(job, "_graph_resources"):
                job._graph_resources = {}
                job.on_release(job._graph_resources.clear)
            worker = threading.current_thread()
            resources = job._graph_resources.get(worker)
            if resources is None:
                resources = _GraphResources()
                job._graph_resources[worker] = resources
                job.on_release(lambda: _release_graph_resources(resources, job))
    state = _GraphState(resources)
    state.job = job
    if state.resources.completion_error is not None:
        raise RuntimeError("graph owner has unproven completion") from state.resources.completion_error
    token = _EXECUTION.set(state)
    try:
        try:
            yield
        except BaseException:
            try:
                cleanup_prefetch_queues()
            except BaseException:
                logging.exception("Failed to release graph execution after an execution error")
            raise
        else:
            if job is None:
                cleanup_prefetch_queues()
            else:
                # An inactive recorder can be replayed by the next submission. An
                # unfinished recording cannot, even if its caller swallowed an error.
                active = any(graph._comfy_active for graph in MALLOC_GRAPHS.values())
                cleanup_prefetch_queues(release_graphs=active)
    finally:
        state.closed = True
        _EXECUTION.reset(token)

def _release_graph_resources(resources, job):
    # MemoryJob calls this after its final stream events complete, before removing
    # reservations, and outside its lock. The final caller need not be the worker.
    state = _GraphState(resources)
    state.job = job
    token = _EXECUTION.set(state)
    try:
        cleanup_prefetch_queues(streams_done=True)
    finally:
        state.closed = True
        _EXECUTION.reset(token)

def _malloc_graph_break():
    _graph_state().resources.malloc_graph_breaks += 1
    logging.debug("Comfy model compiler graph break")

def malloc_graph_enabled(device):
    return not args.disable_comfy_compiler and dinkster_inference.memory_management.aimdo_enabled and dinkster_inference.model_management.is_device_cuda(device)

def diffusion_graphs_enabled():
    global DIFFUSION_GRAPHS_WARNED
    if PerformanceFeature.DiffusionGraphs not in args.fast:
        return False
    # Block graphs replay into inputs that are reallocated every step. Only cudaMallocAsync routes
    # those allocations through the allocation graph that keeps their addresses stable.
    try:
        backend = torch.cuda.get_allocator_backend()
    except Exception:
        backend = None
    if backend == "cudaMallocAsync":
        return True
    if not DIFFUSION_GRAPHS_WARNED:
        DIFFUSION_GRAPHS_WARNED = True
        logging.warning("--fast diffusion_graphs requires the cudaMallocAsync allocator (--cuda-malloc), disabling it.")
    return False

class _PauseMallocGraph:
    def __init__(self, sync=False):
        self.sync = sync

    def __enter__(self):
        graph = MALLOC_GRAPHS.get(threading.get_ident())
        if graph is not None and graph._comfy_active:
            graph.pause(sync=self.sync)

    def __exit__(self, *args):
        graph = MALLOC_GRAPHS.get(threading.get_ident())
        if graph is not None and graph._comfy_active:
            graph.resume(sync=self.sync)

def pause_malloc_graph(sync=False):
    return _PauseMallocGraph(sync)

class _MallocGraphScope:
    def __init__(self, device):
        self.device = device

    def __enter__(self):
        malloc_graph_begin(self.device)

    def __exit__(self, exc_type, *args):
        if exc_type is None:
            malloc_graph_end()
        else:
            try:
                cleanup_malloc_graph()
            except BaseException:
                logging.exception("Failed to release allocation graph after an execution error")

def malloc_graph_scope(device):
    return _MallocGraphScope(device)

def malloc_graph_recording():
    return threading.get_ident() in MALLOC_GRAPHS

def _warmup_blas(device):
    with torch.cuda.device(device):
        torch.cuda.current_blas_handle()
        one = torch.empty((2, 2), device=device)
        torch.addmm(one[0], one, one)

def malloc_graph_begin(device):
    ensure_device_available(device)
    if not malloc_graph_enabled(device):
        return
    _graph_state().devices.add(device)
    job = dinkster_inference.memory_reservations.current()
    if job is not None:
        # A graph can record on a device with no explicit working claim. Its
        # compute stream still participates in the job's final completion proof.
        job.queues_on(dinkster_inference.model_management.current_stream(device))
    thread_id = threading.get_ident()
    graph = MALLOC_GRAPHS.get(thread_id)
    if graph is not None and getattr(graph, "_comfy_device", device) != device:
        if graph._comfy_active:
            raise RuntimeError("cannot change device inside an active allocation graph")
        # A recorder belongs to one device. Moving this execution invalidates all
        # addresses captured by the previous recorder before recording on the next.
        cleanup_malloc_graph()
        GRAPH_WARMED_MODULES.clear()
        graph = None
    if graph is None:
        # Keep PyTorch's persistent BLAS workspaces outside the allocation graph.
        _warmup_blas(device)
        capture_stream = GRAPH_CAPTURE_STREAMS.get(device)
        if capture_stream is not None:
            # CUDAGraph.reset() releases workspaces even when its stream is retained.
            with torch.cuda.stream(capture_stream):
                _warmup_blas(device)
        graph = dinkster_aimdo.malloc_graph.record(
            dinkster_inference.model_management.current_stream(device), args.assert_graph_breaks
        )
        graph._comfy_cuda_graph_modules = weakref.WeakSet()
        graph._comfy_device = device
        graph._comfy_depth = 0
        MALLOC_GRAPHS[thread_id] = graph
    else:
        graph.push()
    if hasattr(ck, "set_allocation_context"):
        ck.set_allocation_context(pause_malloc_graph())
    graph._comfy_active = True
    graph._comfy_depth += 1
    _graph_state().resources.malloc_graph_used = True

def malloc_graph_end():
    thread_id = threading.get_ident()
    graph = MALLOC_GRAPHS.get(thread_id)
    if graph is not None and graph._comfy_active:
        if graph.pop():
            _malloc_graph_break()
        graph._comfy_depth = max(0, getattr(graph, "_comfy_depth", 1) - 1)
        graph._comfy_active = graph._comfy_depth > 0

def cleanup_malloc_graph(*, streams_done=False):
    state = _graph_state()
    if state.resources.completion_error is not None:
        raise RuntimeError("graph owner has unproven completion") from state.resources.completion_error
    graph = MALLOC_GRAPHS.get(state.resources.thread)
    first_error = None
    if graph is not None:
        try:
            if graph._comfy_active:
                graph.abort()
                graph._comfy_active = False
            elif not streams_done:
                device = getattr(graph, "_comfy_device", None)
                with dinkster_inference.model_management.cuda_device_context(device) if device is not None and torch.cuda.is_initialized() else contextlib.nullcontext():
                    dinkster_inference.model_management.synchronize()
        except BaseException as error:
            device = getattr(graph, "_comfy_device", None)
            if not streams_done and not dinkster_inference.model_management.completion_fallback([device], error=error):
                raise
            first_error = error
            streams_done = True
        for module in graph._comfy_cuda_graph_modules:
            try:
                _drop_graph(module, streams_done=streams_done)
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if state.resources.completion_error is not None:
            raise first_error
        MALLOC_GRAPHS.pop(state.resources.thread, None)
        state.resources.malloc_graph_rogues += graph.rogue_count
        del graph
    if first_error is not None:
        raise first_error

def pin_modules(comfy_modules, device, dtype=None, *, offload_stream=None, transfer_only=False, prefaulted=False, scratch_hold=None):
    registerable_size = 0
    for s in comfy_modules:
        registerable_size += dinkster_inference.memory_management.vram_aligned_size([s.weight, s.bias])
        for param_key in ("weight", "bias"):
            lowvram_fn = getattr(s, param_key + "_lowvram_function", None)
            if lowvram_fn is not None:
                registerable_size += lowvram_fn.memory_required()

    options = {} if offload_stream is None else {"offload_stream": offload_stream}
    if prefaulted:
        options["prefaulted"] = True
    if scratch_hold is not None:
        options["scratch_hold"] = scratch_hold
    offload_stream, fully_faulted = dinkster_inference.ops.cast_modules_with_vbar(comfy_modules, None, device, None, True, return_faulted=True, **options)
    if not (comfy_modules and comfy_modules[0]._pin_state["fast_disk"]):
        dinkster_inference.model_management.ensure_pin_registerable(registerable_size)
    if not transfer_only:
        resolve_pinned_modules(comfy_modules, device, dtype, offload_stream, fully_faulted)
    return offload_stream, fully_faulted

def resolve_pinned_modules(comfy_modules, device, dtype, offload_stream, fully_faulted):
    dinkster_inference.model_management.sync_stream(device, offload_stream)
    if fully_faulted and dtype is not None:
        for comfy_module in comfy_modules:
            dinkster_inference.ops.resolve_cast_module_with_vbar(comfy_module, dtype, device, dtype, None, False, return_weights=False)
    # A miss whose modules all have VBAR slots and no runtime weight functions is resolved
    # here rather than in the forward, so the block is combined and relaid out on its first
    # residency and the eager warm pass runs the kernels the graph captures on the next hit.
    elif dtype is not None and all(dinkster_inference.model_management.PREFETCHED_CASTS[s]["signature"] is not None and not getattr(s, param_key + "_function", []) for s in comfy_modules for param_key in ("weight", "bias")):
        for comfy_module in comfy_modules:
            dinkster_inference.ops.resolve_cast_module_with_vbar(comfy_module, dtype, device, dtype, None, False, return_weights=False)
    else:
        return
    relayout = []
    for s in comfy_modules:
        if s._v_relayout:
            continue
        s._v_relayout = True
        group = s._combined_linear
        if group is not None and s is group.linears[0]:
            group.prepare(device)
            relayout.append(group)
        relayout.append(s)
    for s in relayout:
        if isinstance(s, (dinkster_inference.ops.MixedPrecisionOp, dinkster_inference.ops.CombinedLinear)) and isinstance(s._v_weight, QuantizedTensor) and not s._full_precision_mm:
            storage = dinkster_aimdo.torch.aimdo_to_tensor(s._v, device)
            if s.comfy_gemv_optimized:
                s._v_weight = s._v_weight.optimize_for_gemv(storage)
            else:
                s._v_weight = s._v_weight.optimize_for_gemm(storage)

class _PrefetchQueue(list):
    # The ordinary head owns the computing unit. Only this one additional unit
    # may be in flight; it uses the existing per-stream AIMDO cast buffers.
    staged = None
    staged_key = None
    consumer_stream = None
    block_streaming = False

def _staging_key(roots, device):
    # Only weight/bias supply the copied bytes. Direct-loaded norms and separate
    # activation scales are read by the core, not from this transfer.
    modules = tuple(s for root in roots for s in root.modules() if hasattr(s, "_v"))
    weights = _graph_weights(modules, recurse=False, copied_only=True)
    if weights is None:
        return None
    return (device, tuple(id(root) for root in roots), weights,
            tuple((tuple(s._v_signature) if getattr(s, "_v_signature", None) is not None else None,
                   id(getattr(s, key + "_lowvram_function", None)),
                   getattr(getattr(s, key, None), "_model_dtype", None),
                   id(getattr(s, "_combined_linear", None)))
                  for s in modules for key in ("weight", "bias")))

def _stage_next(queue, device):
    if not isinstance(queue, _PrefetchQueue):
        return "extension_queue"
    if queue.staged is not None:
        return "already_staged"
    if len(queue) < 2 or queue[1] is None:
        return "end_of_queue"
    if dinkster_inference.model_management.NUM_STREAMS < 2 or not dinkster_inference.model_management.is_device_cuda(device) or torch.compiler.is_compiling():
        return "device_or_stream_count"
    roots = queue[1] if isinstance(queue[1], (list, tuple)) else (queue[1],)
    modules = list(dict.fromkeys(s for root in roots for s in root.modules() if hasattr(s, "_v")))
    if not modules:
        return "no_vbar_modules"
    for s in modules:
        if s in dinkster_inference.model_management.PREFETCHED_CASTS:
            return "shared_prefetch_owner"
        if isinstance(s, dinkster_inference.ops.WritableWeight):
            return "writable_weight"
        if any(getattr(s, key + "_function", []) or getattr(s, key + "_lowvram_function", None) for key in ("weight", "bias")):
            return "runtime_weight_function"
        group = getattr(s, "_combined_linear", None)
        if group is not None and any(peer not in modules for peer in group.linears):
            return "partial_combined_group"
    # Versionless copied payloads cannot pass the later unchanged-weight check.
    # Refuse the whole unit before acquiring readers, scratch or transfer work.
    if _staging_key(roots, device) is None:
        return "versionless_copied_weight"

    # Speculation cannot grow a buffer or fault absent VBAR pages. Spans outside
    # the watermark have explicitly planned scratch destinations, never faults.
    # The demand path sizes the ordinary buffers; speculation reuses that capacity.
    residency = {}
    scratch_only = set()
    packed_sources = {}
    required = 0
    for s in modules:
        vbar, address, size = s._v
        end = address - vbar.base_addr + size
        if end > vbar.get_watermark() * (32 << 20):
            scratch_only.add(s)
            source = dinkster_inference.pinned_memory.registered_packed_source(s)
            if source is None:
                return "packed_source_unavailable"
            packed_sources[s] = source
        else:
            if vbar not in residency:
                residency[vbar] = vbar.get_residency()
            first = (address - vbar.base_addr) // (32 << 20)
            last = (end + (32 << 20) - 1) // (32 << 20)
            if last > len(residency[vbar]) or not all(flag & 1 for flag in residency[vbar][first:last]):
                return "nonresident_vbar_page"
        weights = [s.weight, s.bias]
        geometry = dinkster_inference.memory_management.tensors_to_geometries(weights)
        needs_cast = any(data is not None and data.dtype != target.dtype for data, target in zip(weights, geometry))
        # Match cast_modules_with_vbar: native destinations need no scratch
        # slot unless source dtype conversion needs temporary storage.
        if not needs_cast and s not in scratch_only:
            continue
        if s in packed_sources:
            pin = packed_sources[s][2]
        else:
            fast_disk = s._pin_state["fast_disk"]
            pin = dinkster_inference.pinned_memory.get_pin(s, subset="weights-fast" if fast_disk else "weights", register=False)
            if pin is None and not fast_disk:
                pin = dinkster_inference.pinned_memory.get_pin(s, subset="weights-loaded", register=False)
        required += dinkster_inference.memory_management.vram_aligned_size([pin] if pin is not None else weights)
        if needs_cast and s in scratch_only:
            required += dinkster_inference.memory_management.vram_aligned_size(geometry)

    # Refused speculation must not rotate demand's stream counter or register
    # unused host pins. Reuse another already-warmed slot without allocating it.
    streams = [stream for stream in list(dinkster_inference.model_management.STREAM_AIMDO_CAST_BUFFERS)
               if stream != queue[0][0] and stream.device == device]
    if not streams:
        return "no_other_stream"
    refused = "scratch_busy"
    for stream in streams:
        hold = dinkster_inference.model_management.claim_scratch(stream, device, modules[0])
        if hold is None:
            continue
        try:
            # Claim before inspecting capacity: the hold keeps this generation's
            # buffer from being replaced until its actual readers give it back.
            buffer = dinkster_inference.model_management.STREAM_AIMDO_CAST_BUFFERS.get(stream)
            capacity = 0 if buffer is None else buffer.size()
        except BaseException:
            dinkster_inference.model_management.release_scratch(hold, modules[0])
            raise
        if buffer is not None and capacity >= required:
            break
        dinkster_inference.model_management.release_scratch(hold, modules[0])
        refused = "cast_buffer_capacity:{}<{}".format(capacity, required)
    else:
        return refused
    try:
        if any(dinkster_inference.pinned_memory.registered_packed_source(s, source) is None
               for s, source in packed_sources.items()):
            return "packed_source_changed"
        job = dinkster_inference.memory_reservations.current()
        if job is not None:
            job.queues_on(stream)
        # Publish partial ownership before transfer so cancellation/error cleanup can
        # release all successful faults, even if a later member's copy fails.
        queue.staged = (stream, (roots[0], modules), False)
        refused = None
        try:
            # Retain every packed source before faulting peers. Eviction must
            # neither unregister nor steal/truncate it while its copy is pending.
            for s, source in packed_sources.items():
                if dinkster_inference.pinned_memory.registered_packed_source(s, source, acquire=True) is None:
                    refused = "packed_source_changed"
                    break
                dinkster_inference.model_management.PREFETCHED_CASTS[s] = {
                    "signature": None, "resident": False, "allocation": s._v,
                    "planned_scratch": True, "packed_source": source,
                }
            for s in modules:
                if refused is not None:
                    break
                if s in scratch_only:
                    continue
                # Below-watermark transfers also read the model's host pins.
                # Keep their original owner until proven cleanup, even when
                # the caster chooses a source other than a planned packed pin.
                with dinkster_inference.memory_reservations.LOCK:
                    pins = s._pin_state
                    if not dinkster_inference.memory_reservations.staging_reader(pins):
                        refused = "packed_source_changed"
                        break
                    record = {"signature": None, "resident": False, "allocation": s._v,
                              "staging_pin_state": pins}
                    dinkster_inference.model_management.PREFETCHED_CASTS[s] = record
                signature = dinkster_aimdo.model_vbar.vbar_fault(s._v)
                if signature is None:
                    refused = "vbar_fault_refused"
                    break
                record["signature"] = signature
                record["resident"] = dinkster_aimdo.model_vbar.vbar_signature_compare(signature, s._v_signature)
        except Exception:
            refused = "vbar_fault_error"
        if refused is None and dinkster_inference.model_management.scratch_hold(stream, modules[0]) is not hold:
            refused = "stale_scratch_hold"
        if refused is None and any(dinkster_inference.pinned_memory.registered_packed_source(s, source) is None
                                   for s, source in packed_sources.items()):
            refused = "packed_source_changed"
        if refused is not None:
            cleanup_prefetched_modules(roots[0], modules)
            queue.staged = None
            return refused
        stream.wait_stream(dinkster_inference.model_management.current_stream(device))
        try:
            stream, fully_faulted = pin_modules(modules, device, offload_stream=stream, transfer_only=True, prefaulted=True, scratch_hold=hold)
        except dinkster_inference.pinned_memory.PackedSourceUnavailable:
            # The caster rechecks the entire unit before submitting any copy.
            # A lost/replaced source is a demand miss, not permission to repack.
            cleanup_prefetched_modules(roots[0], modules)
            queue.staged = None
            return "packed_source_changed"
        queue.staged = (stream, (roots[0], modules), fully_faulted)
        queue.staged_key = _staging_key(roots, device)
        return "staged"
    finally:
        # The first module was the admission reader. Keep it only if it actually
        # uses scratch; other writing members now own their own reader records.
        if dinkster_inference.model_management.PREFETCHED_CASTS.get(modules[0], {}).get("scratch") is not hold:
            dinkster_inference.model_management.release_scratch(hold, modules[0])

@dinkster_inference.memory_reservations.cleaning_up()
def cleanup_prefetched_modules(module, comfy_modules):
    state = _graph_state()
    if state.resources.completion_error is not None:
        raise RuntimeError("prefetch owner has unproven completion") from state.resources.completion_error
    # Released records must not survive as reusable casts. Ambiguous staged
    # release instead quarantines the owner and its records, blocking reuse.
    # Clean up every module, then raise the first error.
    first_error = None
    for s in comfy_modules:
        try:
            dinkster_inference.model_management.cleanup_cast_module(s)
        except Exception as e:
            if first_error is None:
                first_error = e
    if state.resources.completion_error is not None:
        raise first_error
    batches = state.block_pins.get(module, [])
    blocks = batches.pop(0) if batches else ()
    if not batches:
        state.block_pins.pop(module, None)
    for block in blocks:
        try:
            dinkster_aimdo.model_vbar.vbar_unpin(block)
        except Exception as e:
            if first_error is None:
                first_error = e
    if first_error is not None:
        raise first_error

def _reap_retired_prefetches(*, wait=False, keep=0, streams_done=False):
    state = _graph_state()
    if state.resources.completion_error is not None:
        raise RuntimeError("prefetch owner has unproven completion") from state.resources.completion_error
    while len(state.retired_prefetches) > keep:
        completion, consumer, transfer, module, modules = state.retired_prefetches[0]
        if not streams_done:
            try:
                if wait:
                    completion.synchronize()
                elif not completion.query():
                    break
            except BaseException as error:
                dinkster_inference.model_management.completion_fallback(state.devices, error=error)
                raise
        # The event proves these readers complete, not later compute submitted
        # on the same stream. Do not add a dependency on that newer work.
        for child in modules:
            record = state.prefetches.get(child)
            if record is not None:
                record["reader_complete"] = True
        try:
            cleanup_prefetched_modules(module, modules)
        finally:
            if state.resources.completion_error is None:
                state.retired_prefetches.pop(0)

def fault_graph_blocks(module, blocks):
    state = _graph_state()
    if state.resources.completion_error is not None:
        raise RuntimeError("graph owner has unproven completion") from state.resources.completion_error
    signatures = []
    pinned = []
    try:
        for block in blocks:
            signature = dinkster_aimdo.model_vbar.vbar_fault(block)
            if signature is None:
                return None
            pinned.append(block)
            signatures.append(signature)
        # Each successful acquisition has a matching release, including callers
        # that fault the same root more than once before publishing a queue.
        state.block_pins.setdefault(module, []).append(pinned)
        pinned = []
        return signatures
    finally:
        for block in pinned:
            dinkster_aimdo.model_vbar.vbar_unpin(block)

def _drop_graph(module, *, streams_done=False):
    state = _graph_state()
    if state.resources.completion_error is not None:
        raise RuntimeError("graph owner has unproven completion") from state.resources.completion_error
    graph = state.graphs.get(module)
    if graph is None:
        graph = getattr(module, "_comfy_graph", None)
        if graph is not None and graph.get("owner", _graph_state().resources) is not _graph_state().resources:
            return
    if graph is None:
        return
    # reset() through the bound method surfaces the allocator's benign
    # "uncaptured free of a captured allocation" as catchable Python warnings;
    # a plain del frees from the C++ dealloc path and spams stderr instead
    device = graph.get("device")
    first_error = None
    try:
        if not streams_done and device is not None and torch.cuda.is_initialized():
            # A replay may still be queued when placement or weights change.
            with dinkster_inference.model_management.cuda_device_context(device):
                dinkster_inference.model_management.synchronize()
    except BaseException as error:
        # Publish even legacy entries before fallback can quarantine this owner.
        graph.setdefault("owner", state.resources)
        state.graphs[module] = graph
        if not dinkster_inference.model_management.completion_fallback([device], error=error):
            raise
        first_error = error
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            graph["graph"].reset()
    except BaseException:
        if first_error is None:
            raise
    finally:
        state.graphs.pop(module, None)
        if getattr(module, "_comfy_graph", None) is graph:
            del module._comfy_graph
    if first_error is not None:
        raise first_error

@dinkster_inference.memory_reservations.cleaning_up()
def cleanup_prefetch_queues(*, release_graphs=True, streams_done=False):
    state = _graph_state()
    if state.resources.completion_error is not None:
        raise RuntimeError("graph owner has unproven completion") from state.resources.completion_error
    queues = list(PREFETCH_QUEUES)
    devices = set(state.devices) | set(GRAPH_CAPTURE_STREAMS)
    waits = []
    for _, consumer, transfer, _, _ in state.retired_prefetches:
        for stream in (consumer, transfer):
            if stream is not None and all(stream is not other for other in waits):
                waits.append(stream)
                devices.add(getattr(stream, "device", None))
    for queue in queues:
        consumer = getattr(queue, "consumer_stream", None)
        staged = getattr(queue, "staged", None)
        head = queue[0] if queue else None
        transfer = head[0] if isinstance(head, tuple) and len(head) == 2 and isinstance(head[1], tuple) else None
        for stream in (consumer, staged[0] if staged is not None else None, transfer):
            if stream is not None and all(stream is not other for other in waits):
                waits.append(stream)
                devices.add(getattr(stream, "device", None))
    for _, (stream, device, _) in list(dinkster_inference.model_management.PENDING_VBAR_CASTS.values()):
        devices.add(device)
        if stream is not None and all(stream is not other for other in waits):
            waits.append(stream)
            devices.add(getattr(stream, "device", device))
    first_error = None
    # A failed forward may not have joined its capture stream back to the
    # caller's stream. Join before resetting graphs or returning their memory.
    for device, stream in list(GRAPH_CAPTURE_STREAMS.items()):
        try:
            if not streams_done:
                with dinkster_inference.model_management.cuda_device_context(device) if torch.cuda.is_initialized() else contextlib.nullcontext():
                    dinkster_inference.model_management.sync_stream(device, stream)
                    if release_graphs:
                        dinkster_inference.model_management.synchronize()
        except BaseException as e:
            if first_error is None:
                first_error = e
    if not streams_done:
        # A stream dependency only orders future work; unpinning happens on the
        # host now. Wait for this invocation's compute streams before releasing
        # pins, including when its inactive recorders are kept for another call.
        for device in _graph_state().devices:
            try:
                if device.type == "cuda" and torch.cuda.is_initialized():
                    with dinkster_inference.model_management.cuda_device_context(device):
                        dinkster_inference.model_management.current_stream(device).synchronize()
            except BaseException as e:
                if first_error is None:
                    first_error = e
        for stream in waits:
            try:
                stream.synchronize()
            except BaseException as error:
                if first_error is None:
                    first_error = error
    if first_error is not None:
        if not dinkster_inference.model_management.completion_fallback(devices, error=first_error):
            raise first_error
        streams_done = True
    if release_graphs:
        try:
            if streams_done:
                cleanup_malloc_graph(streams_done=True)
            else:
                cleanup_malloc_graph()
        except BaseException as e:
            if state.resources.completion_error is not None:
                raise first_error if first_error is not None else e
            if first_error is None:
                first_error = e
        for module in list(_graph_state().graphs):
            try:
                _drop_graph(module, streams_done=streams_done)
            except BaseException as e:
                if state.resources.completion_error is not None:
                    raise first_error if first_error is not None else e
                if first_error is None:
                    first_error = e
        GRAPH_CAPTURE_STREAMS.clear()
    # Only proven completion permits detaching ownership. Release errors still
    # attempt the remaining completed entries, but wait errors never do.
    while state.retired_prefetches:
        try:
            _reap_retired_prefetches(streams_done=True)
        except BaseException as error:
            if state.resources.completion_error is not None:
                raise first_error if first_error is not None else error
            if first_error is None:
                first_error = error
    PREFETCH_QUEUES.clear()
    state.devices.clear()
    for queue in queues:
        if isinstance(queue, _PrefetchQueue):
            queue.consumer_stream = None
            queue.staged_key = None
        staged = getattr(queue, "staged", None)
        if staged is not None:
            queue.staged = None
            stream, (prefetched_module, comfy_modules), _ = staged
            try:
                cleanup_prefetched_modules(prefetched_module, comfy_modules)
            except Exception as e:
                if first_error is None:
                    first_error = e
        # Only the head can have been pinned, as (offload_stream, (module, comfy_modules)). Later
        # entries, and a head that was not reached yet, still hold the raw module or module group.
        head = queue[0] if queue else None
        if not isinstance(head, tuple) or len(head) != 2 or not isinstance(head[1], tuple):
            continue
        # A caller may resume this multi-block queue in another invocation. The
        # consumed head is unpinned now; later raw blocks remain in their order.
        queue[0] = None
        prefetched_module, comfy_modules = head[1]
        try:
            cleanup_prefetched_modules(prefetched_module, comfy_modules)
        except Exception as e:
            # Keep unpinning the other queues; report the first failure once they are done.
            if first_error is None:
                first_error = e
    # A failure between graph faulting and queue publication still owns its pins.
    for module in list(state.block_pins):
        for _ in range(len(state.block_pins[module])):
            try:
                cleanup_prefetched_modules(module, [])
            except Exception as e:
                if first_error is None:
                    first_error = e
    try:
        dinkster_inference.model_management.cleanup_vbar_casts()
    except BaseException as e:
        if first_error is None:
            first_error = e
    try:
        dinkster_inference.model_management.finish_cast_reset()
    except BaseException as e:
        if first_error is None:
            first_error = e
    if release_graphs:
        GRAPH_WARMED_MODULES.clear()
        # Retained recorders keep their diagnostics until their owner releases
        # them, including rogue counts only available when the recorder ends.
        resources = _graph_state().resources
        if resources.malloc_graph_used:
            logging.info("Comfy model compiler graph breaks: %d, rogues: %d",
                         resources.malloc_graph_breaks, resources.malloc_graph_rogues)
        resources.malloc_graph_breaks = 0
        resources.malloc_graph_rogues = 0
        resources.malloc_graph_used = False
    if first_error is not None:
        raise first_error

class GraphModuleMetadata:
    """Request-owned discovery, with live registration and enumeration checks."""

    def __init__(self):
        self.roots = ()
        self.trees = ()
        self.registrations = ()
        self.names = {}
        self.identities = {}
        self.enumeration = (torch.nn.Module.modules, torch.nn.Module.named_modules, torch.nn.Module.__getattr__)
        self.weight_signature = None
        self.weight_readers = ()

    def refresh(self, roots):
        roots = tuple(root for root in roots if root is not None)
        if (len(roots) != len(self.roots) or any(a is not b for a, b in zip(roots, self.roots))
                or any(type(module) is not cls
                       or cls.modules is not self.enumeration[0]
                       or cls.named_modules is not self.enumeration[1]
                       or cls.__getattribute__ is not torch.nn.Module.__getattribute__
                       or "modules" in module.__dict__ or "named_modules" in module.__dict__
                       or len(module._modules) != len(children)
                       or (children and (tuple(module._modules) != names
                                         or any(a is not b for a, b in zip(module._modules.values(), children))))
                       for module, cls, names, children in self.registrations)):
            self.roots = roots
            self.trees = tuple(tuple(root.modules()) for root in roots)
            modules = dict.fromkeys(roots)
            modules.update(dict.fromkeys(module for tree in self.trees for module in tree))
            self.registrations = tuple((module, type(module), tuple(module._modules), tuple(module._modules.values()))
                                       for module in modules)
            self.names.clear()
            self.identities = {module: (id(module), type(module)) for tree in self.trees for module in tree}
            self.weight_signature = None
            self.weight_readers = ()
        return self.trees

    def weight_names(self, module):
        names = self.names.get(module)
        parameters, buffers = module._parameters.keys(), module._buffers.keys()
        if names is None or parameters != names[0] or buffers != names[1]:
            names = (set(parameters), set(buffers), tuple(sorted({"weight", "bias"} | parameters | buffers)))
            self.names[module] = names
        return names[2]

    def plain_runtime_modules(self):
        # A tree observation can cross only ordinary field reads. Descriptors,
        # custom enumeration and adapters retain the later fresh observation.
        classes, comfy_modules = set(), set()
        for module, cls, _, _ in self.registrations:
            if type(cls) is not type:
                return None
            if cls not in classes:
                classes.add(cls)
                for name, expected in (("__getattribute__", object.__getattribute__),
                                       ("__getattr__", self.enumeration[2]),
                                       ("modules", self.enumeration[0]),
                                       ("named_modules", self.enumeration[1]),
                                       ("__hash__", object.__hash__), ("__eq__", object.__eq__)):
                    # Inspect raw class dictionaries: fetching a descriptor to
                    # ask whether it is safe could itself run arbitrary code.
                    value = next((base.__dict__[name] for base in cls.__mro__ if name in base.__dict__), None)
                    if value is not expected:
                        return None
                for base in cls.__mro__:
                    namespace = base.__dict__
                    descriptor = namespace.get("__dict__")
                    if descriptor is not None and type(descriptor) is not GetSetDescriptorType:
                        return None
                    for name in ("_v", "_v_block", "weight_function", "bias_function", "_dynamic_hook_adapters", "_comfy_graph", "_parameters", "_buffers", "_modules"):
                        if name in namespace and type(namespace[name]) not in (type(None), tuple, list, dict, bool, int):
                            return None
            fields = module.__dict__
            if (type(fields) is not dict or "modules" in fields or "named_modules" in fields
                    or type(fields.get("_parameters")) is not dict
                    or type(fields.get("_buffers")) is not dict
                    or type(fields.get("_modules")) is not dict):
                return None
            if getattr(module, "_dynamic_hook_adapters", None) is not None:
                return None
            if hasattr(module, "_v"):
                for name in ("weight_function", "bias_function"):
                    functions = getattr(module, name, ())
                    if type(functions) not in (tuple, list) or functions:
                        return None
                comfy_modules.add(module)
        # Preserve repeated roots/children in the execution trees, even though
        # registration witnesses contain each module only once.
        return [module for tree in self.trees for module in tree if module in comfy_modules]

    def weights_unchanged(self):
        if self.weight_signature is None:
            return False
        for module, slots, names, fields in self.weight_readers:
            if (slots[0] != id(getattr(module, "_v", None))
                    or slots[1] != id(getattr(module, "_v_signature", None))
                    or names != self.weight_names(module)):
                return False
            for name, function_name, expected in fields:
                value = getattr(module, name, None)
                if (id(value) != expected[1] or isinstance(value, QuantizedTensor)
                        or isinstance(value, torch.Tensor) != (expected[3] is not None)):
                    return False
                if expected[3] is not None:
                    try:
                        if value._version != expected[2]:
                            return False
                    except RuntimeError:
                        return False
                    device, dtype, shape, pointer = expected[3]
                    if value.device != device or value.dtype != dtype or value.shape != shape or value.data_ptr() != pointer:
                        return False
                functions = getattr(module, function_name, ())
                if type(functions) in (tuple, list):
                    if len(functions) != len(expected[4]) or (functions and any(id(fn) != old for fn, old in zip(functions, expected[4]))):
                        return False
                elif tuple(id(fn) for fn in functions) != expected[4]:
                    return False
        return True


def _graph_weights(roots, *, recurse=True, copied_only=False, metadata=None, observed_trees=None):
    # VBAR placement signatures do not describe in-place weight updates or a
    # changed cast/patch function. Keep only identity/version metadata, not tensors.
    if not recurse or copied_only:
        metadata = None
    trees = ((metadata.refresh(roots) if observed_trees is None else observed_trees) if metadata is not None
             else (root.modules() if recurse else (root,) for root in roots))
    if metadata is not None and metadata.weights_unchanged():
        return metadata.weight_signature
    weights, readers = [], []
    cacheable = metadata is not None
    for tree in trees:
        for module in tree:
            slots = (id(getattr(module, "_v", None)), id(getattr(module, "_v_signature", None)))
            weights.append(slots)
            names = ("bias", "weight") if copied_only else metadata.weight_names(module) if metadata is not None else sorted({"weight", "bias"} | module._parameters.keys() | module._buffers.keys())
            fields = [] if cacheable else None
            for name in names:
                value = getattr(module, name, None)
                components = [(name, value)]
                if isinstance(value, QuantizedTensor):
                    cacheable = False
                    # Packed data and embedded scales have independent version
                    # counters. Their mutations do not update the wrapper.
                    inner, _ = value.__tensor_flatten__()
                    components.extend((name + "." + field, getattr(value, field)) for field in inner)
                for component, tensor in components:
                    try:
                        version = tensor._version if isinstance(tensor, torch.Tensor) else None
                    except RuntimeError:
                        # Versionless copied bytes cannot be established unchanged.
                        if copied_only:
                            return None
                        version = object()
                        cacheable = False
                    placement = (tensor.device, tensor.dtype, tuple(tensor.shape), tensor.data_ptr()) if isinstance(tensor, torch.Tensor) else None
                    entry = (component, id(tensor), version, placement, tuple(id(fn) for fn in getattr(module, name + "_function", ())))
                    weights.append(entry)
                    if cacheable:
                        fields.append((name, name + "_function", entry))
            if cacheable:
                readers.append((module, slots, names, fields))
    signature = tuple(weights)
    if metadata is not None:
        metadata.weight_signature = signature if cacheable else None
        metadata.weight_readers = readers if cacheable else ()
    return signature

def prefetch_queue_pop(queue, device, module, dtype=None, core=None, enable_graph=False, generator=None, malloc_scope=None, malloc_close_scope=False, graph_key=None, graph_metadata=None):
    """Replay only when the caller supplies a key for every captured input.

    Without a key, execute the core eagerly even when graph execution is enabled.
    The key must change when input storage, metadata or captured Python state does.
    """
    ensure_device_available(device)
    _graph_state().devices.add(device)
    lookahead = not enable_graph
    # A staged eager unit must be consumed through its transfer record, even if
    # the caller changes graph eligibility at this boundary.
    if getattr(queue, "staged", None) is not None:
        enable_graph = False
    malloc_graph = MALLOC_GRAPHS.get(threading.get_ident())
    if malloc_graph is not None and not malloc_graph._comfy_active:
        malloc_graph = None
    lookahead = lookahead and malloc_graph is None
    enable_graph = enable_graph and graph_key is not None and malloc_graph is not None and not args.disable_cuda_graphs and dinkster_inference.model_management.is_device_cuda(device) and getattr(module, "_v_block", None) is not None
    if queue is None:
        if malloc_graph is not None and malloc_scope is not None:
            if malloc_close_scope and module is not None and malloc_graph.iterate(None):
                _malloc_graph_break()
            if malloc_graph.iterate(malloc_scope if module is not None else None):
                _malloc_graph_break()
        if core is not None:
            dinkster_inference.model_management.throw_exception_if_processing_interrupted()
            core()
        return

    if not any(owned is queue for owned in PREFETCH_QUEUES):
        PREFETCH_QUEUES.append(queue)
    capture_stream = None
    if enable_graph:
        capture_stream = GRAPH_CAPTURE_STREAMS.get(device)
        if capture_stream is None:
            capture_stream = torch.cuda.Stream(device=device)
            # Keep PyTorch's persistent BLAS workspaces outside the allocation graph.
            malloc_graph.pause()
            with torch.cuda.stream(capture_stream):
                dinkster_inference.model_management.throw_exception_if_processing_interrupted()
                _warmup_blas(device)
            malloc_graph.resume()
            GRAPH_CAPTURE_STREAMS[device] = capture_stream
            reservations = sys.modules.get("dinkster_inference.memory_reservations")
            job = reservations.current() if reservations is not None else None
            if job is not None:
                job.queues_on(capture_stream)

    prefetch = queue[1]
    prefetch_modules = prefetch if isinstance(prefetch, (list, tuple)) else (prefetch,)
    module_trees = (graph_metadata.refresh(prefetch_modules) if graph_metadata is not None
                    else tuple(tuple(root.modules()) for root in prefetch_modules if root is not None))
    observed_trees = None
    comfy_modules = None
    if (enable_graph and graph_metadata is not None and type(module) is torch.nn.Module
            and type(queue) in (list, _PrefetchQueue) and queue[0] is None
            and not _graph_state().retired_prefetches
            and all(type(module.__dict__.get(name)) is dict for name in ("_parameters", "_buffers", "_modules"))):
        comfy_modules = graph_metadata.plain_runtime_modules()
        if comfy_modules is not None:
            observed_trees = module_trees
    if comfy_modules is None:
        comfy_modules = [s for tree in module_trees for s in tree if hasattr(s, "_v")]
        runtime_modules = ((s for tree in module_trees for s in tree) if graph_metadata is not None else
                           (s for root in prefetch_modules if root is not None for s in root.modules()))
        runtime_weights = (any(getattr(s, key + "_function", []) for s in comfy_modules for key in ("weight", "bias"))
                           or any(getattr(s, "_dynamic_hook_adapters", None) is not None
                                  and s._dynamic_hook_adapters.selected(s) is not None
                                  for s in runtime_modules))
    else:
        runtime_weights = False
    blocks = [root._v_block for root in prefetch_modules if getattr(root, "_v_block", None) is not None] if enable_graph else []
    # Retire the previous use before acquiring this use's graph pins. The same
    # root can transition from an eager queue head with no graph pins to replay.
    state = _graph_state()
    _reap_retired_prefetches()
    if (enable_graph or malloc_graph is not None or prefetch is None
            or any(root is retired[3] or any(s in retired[4] for s in comfy_modules)
                   for retired in state.retired_prefetches for root in prefetch_modules)):
        _reap_retired_prefetches(wait=True)
    consumed = queue[0]
    if consumed is not None:
        consumer_stream = getattr(queue, "consumer_stream", None)
        offload_stream, prefetch_state = consumed
        prefetched_module, consumed_modules = prefetch_state
        deferred = (isinstance(queue, _PrefetchQueue) and queue.staged is None
                    and not enable_graph and malloc_graph is None and prefetch is not None
                    and dinkster_inference.model_management.NUM_STREAMS > 1
                    and callable(getattr(consumer_stream, "record_event", None))
                    and consumed_modules is not None and not state.block_pins.get(prefetched_module)
                    and all(root is not prefetched_module for root in prefetch_modules)
                    and not any(s in consumed_modules for s in comfy_modules))
        if deferred:
            # Leave at most one retired use per other offload stream. Waiting
            # for an older event still allows this copy to overlap the last use.
            _reap_retired_prefetches(wait=True, keep=dinkster_inference.model_management.NUM_STREAMS - 2)
            completion = dinkster_inference.model_management.record_cast_completion(device, consumer_stream)
            state.retired_prefetches.append((completion, consumer_stream, offload_stream, prefetched_module, consumed_modules))
            for child in consumed_modules:
                record = state.prefetches.get(child)
                if record is not None:
                    record["retired_prefetch"] = True
        else:
            if consumer_stream is not None:
                consumer_stream.synchronize()
            if offload_stream is not None:
                offload_stream.wait_stream(dinkster_inference.model_management.current_stream(device))
            if consumed_modules is not None:
                cleanup_prefetched_modules(prefetched_module, consumed_modules)
    queue.pop(0)

    signatures = None
    graph_hit = False
    graph = _graph_state().graphs.get(module, getattr(module, "_comfy_graph", None)) if enable_graph else None
    replaced = graph is not None
    if type(graph) is not dict or type(graph.get("device", device)) is not torch.device or type(graph.get("ready", True)) is not bool:
        observed_trees = None
    if graph is not None and (graph.get("owner", _graph_state().resources) is not _graph_state().resources
                              or graph.get("device", device) != device):
        graph = None
    if graph is not None and not graph.get("ready", True):
        _drop_graph(module)
        graph = None
        observed_trees = None
    if runtime_weights:
        # A temporary wrapper makes this call eager without destroying a graph
        # that can become eligible again when the wrapper is removed.
        graph = None
    if graph is not None and "weights" in graph and graph["weights"] != _graph_weights(prefetch_modules, metadata=graph_metadata, observed_trees=observed_trees):
        _drop_graph(module)
        graph = None
    # Page identity and callable identity do not establish effective weights.
    # Dirty resolved weights and runtime hooks must take the normal cast path.
    weight_signatures = tuple(s._v_signature for s in comfy_modules)
    if graph is not None and (runtime_weights or any(signature is None for signature in weight_signatures)
                              or weight_signatures != graph.get("weight_signatures", ())):
        _drop_graph(module)
        graph = None
    if graph is not None:
        signatures = fault_graph_blocks(module, blocks)
        if signatures is not None:
            graph_hit = (graph.get("key") == graph_key and len(signatures) == len(graph["signatures"])
                         and all(dinkster_aimdo.model_vbar.vbar_signature_compare(a, b) for a, b in zip(signatures, graph["signatures"])))
        if not graph_hit:
            _drop_graph(module)
            graph = None

    if malloc_graph is not None and malloc_scope is not None:
        if malloc_close_scope and module is not None and not graph_hit and malloc_graph.iterate(None):
            _malloc_graph_break()
        if malloc_graph.iterate(malloc_scope if module is not None and not graph_hit else None):
            _malloc_graph_break()

    if isinstance(queue, _PrefetchQueue) and dinkster_inference.model_management.is_device_cuda(device):
        queue.consumer_stream = dinkster_inference.model_management.current_stream(device)

    if graph_hit:
        queue[0] = (None, (module, []))
        dinkster_inference.model_management.throw_exception_if_processing_interrupted()
        with dinkster_inference.memory_reservations.cuda_graph_replay(device):
            graph["graph"].replay()
        return

    fully_faulted = False
    if prefetch is not None:
        # Keep partially pinned groups reachable if pinning raises.
        queue[0] = (None, (module, comfy_modules))
        staged = getattr(queue, "staged", None)
        if staged is not None and (queue.staged_key is None or queue.staged_key != _staging_key(prefetch_modules, device) or any(
                (hold := dinkster_inference.model_management.PREFETCHED_CASTS.get(s, {}).get("scratch")) is not None
                and dinkster_inference.model_management.scratch_hold(hold.stream, s) is not hold for s in staged[1][1])):
            # A completed copy is not permission to consume a changed placement,
            # weight, runtime policy or scratch generation.
            stream, (staged_root, staged_modules), _ = staged
            stream.synchronize()
            cleanup_prefetched_modules(staged_root, staged_modules)
            queue.staged = None
            queue.staged_key = None
            staged = None
        if staged is None:
            offload_stream, fully_faulted = pin_modules(comfy_modules, device, dtype)
        else:
            offload_stream, (_, staged_modules), fully_faulted = staged
            queue.staged = None
            queue.staged_key = None
            queue[0] = (offload_stream, (module, staged_modules))
            resolve_pinned_modules(staged_modules, device, dtype, offload_stream, fully_faulted)
        queue[0] = (offload_stream, (module, comfy_modules))

    if prefetch is not None and lookahead and getattr(queue, "block_streaming", False):
        _stage_next(queue, device)

    if core is not None:
        dinkster_inference.model_management.throw_exception_if_processing_interrupted()
        if enable_graph and fully_faulted and not runtime_weights and module in GRAPH_WARMED_MODULES:
            if signatures is None:
                signatures = fault_graph_blocks(module, blocks)
            if signatures is not None:
                _drop_graph(module)
                malloc_graph.pause()
                if replaced:
                    with torch.cuda.stream(capture_stream):
                        dinkster_inference.model_management.throw_exception_if_processing_interrupted()
                        _warmup_blas(device)
                graph = torch.cuda.CUDAGraph()
                # Own the graph before capture: a failing core must still reset it.
                entry = {"graph": graph, "signatures": signatures,
                         "owner": _graph_state().resources, "device": device, "ready": False}
                _graph_state().graphs[module] = entry
                malloc_graph._comfy_cuda_graph_modules.add(module)
                if generator is not None:
                    graph.register_generator_state(generator)
                malloc_graph.resume()
                # Capture-time VBAR eviction is safe after prior work completes.
                dinkster_inference.model_management.synchronize()
                capture_stream.wait_stream(dinkster_inference.model_management.current_stream(device))
                malloc_graph.pause(sync=True)
                dinkster_inference.model_management.throw_exception_if_processing_interrupted()
                with dinkster_inference.memory_reservations.cuda_graph_capture(device), malloc_graph.use_stream(capture_stream):
                    with torch.cuda.graph(graph, stream=capture_stream, capture_error_mode="thread_local"):
                        malloc_graph.resume()
                        core()
                        malloc_graph.pause()
                malloc_graph.resume(sync=True)
                dinkster_inference.model_management.current_stream(device).wait_stream(capture_stream)
                dinkster_inference.model_management.throw_exception_if_processing_interrupted()
                with dinkster_inference.memory_reservations.cuda_graph_replay(device):
                    graph.replay()
                entry["weights"] = _graph_weights(prefetch_modules, metadata=graph_metadata)
                entry["weight_signatures"] = tuple(s._v_signature for s in comfy_modules)
                entry["key"] = graph_key
                entry["ready"] = True
                module._comfy_graph = entry
                return
        if capture_stream is None:
            core()
        else:
            capture_stream.wait_stream(dinkster_inference.model_management.current_stream(device))
            with torch.cuda.stream(capture_stream), malloc_graph.use_stream(capture_stream):
                core()
            dinkster_inference.model_management.current_stream(device).wait_stream(capture_stream)
            GRAPH_WARMED_MODULES.add(module)

def make_prefetch_queue(queue, device, transformer_options):
    ensure_device_available(device)
    if (not transformer_options.get("prefetch_dynamic_vbars", False)
        or dinkster_inference.model_management.NUM_STREAMS == 0
        or dinkster_inference.model_management.is_device_cpu(device)
        or not dinkster_inference.model_management.device_supports_non_blocking(device)):
        return None

    # Extension callbacks may change a later unit's weights at a block boundary.
    # Keep their demand-time semantics rather than staging across that boundary.
    queue_type = list if any(transformer_options.get(key) for key in ("patches", "patches_replace", "wrappers", "callbacks", "hooks")) else _PrefetchQueue
    queue = queue_type([None] + queue + [None])
    if isinstance(queue, _PrefetchQueue):
        queue.block_streaming = transformer_options.get("block_streaming") is True
    PREFETCH_QUEUES.append(queue)
    return queue


def diffusion_graph_layout_compatible(blocks):
    return bool(blocks) and all(
        getattr(block, "_comfy_diffusion_layout", None) is not None
        and getattr(block, "_v_block", None) is not None
        and block._comfy_diffusion_layout == id(block._v_block[0])
        for block in blocks
    )


def diffusion_graph_group_size(blocks, device, transformer_options, enabled=True):
    """Opt in only when replay cannot skip a caller's Python execution boundary."""
    size = transformer_options.get("diffusion_graph_group_size", 0)
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ValueError("diffusion_graph_group_size must be a nonnegative integer")
    if "minimax_h3_sequence_split" in transformer_options or "flux_sequence_split" in transformer_options:
        return 0
    if not size or not enabled or dinkster_inference.model_management.in_training or torch.is_grad_enabled():
        return 0
    if not diffusion_graph_layout_compatible(blocks):
        return 0
    if (not dinkster_inference.model_management.is_device_cuda(device)
        or not malloc_graph_enabled(device) or args.disable_cuda_graphs or not diffusion_graphs_enabled()):
        return 0
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return 0

    def has_callback(value):
        if callable(value):
            return True
        if isinstance(value, dict):
            return any(has_callback(v) for v in value.values())
        if isinstance(value, (tuple, list)):
            return any(has_callback(v) for v in value)
        return False

    if has_callback(transformer_options) or any(transformer_options.get(key) for key in (
        "patches", "patches_replace", "context_window_mapping", "context_handler",
        "seamless_tiling", "torus", "distributed", "sequence_parallel",
    )):
        return 0
    hooks = torch.nn.modules.module
    if hooks._global_forward_hooks or hooks._global_forward_pre_hooks:
        return 0
    if any(m._forward_hooks or m._forward_pre_hooks for block in blocks for m in block.modules()):
        return 0
    return size


def run_prefetch_blocks(blocks, device, dtype, transformer_options, core, group_size=0, graph_inputs=(), *, ordinary_prefetch=True):
    """Run existing block bodies, grouping only resident VBAR units for replay.

    The callback copies results into its input tensors when its third argument is true,
    so replay leaves the same live tensors available to the rest of the forward.
    The caller preserves its ordinary loop's cast granularity. Explicit streaming
    and eligible replay opt into block casts through the same queue on every rank.
    """
    blocks = list(blocks)
    groups = []
    residency = {}
    for i, block in enumerate(blocks):
        resident = False
        allocation = getattr(block, "_v_block", None)
        if group_size > 1 and allocation is not None:
            vbar, address, length = allocation
            if vbar not in residency:
                residency[vbar] = vbar.get_residency()
            # ModelVBAR pages are 32 MiB; intervals can start and end within a page.
            page_size = 32 * 1024 ** 2
            first = (address - vbar.base_addr) // page_size
            stop = (address - vbar.base_addr + length + page_size - 1) // page_size
            pages = residency[vbar][first:stop]
            resident = bool(pages) and len(pages) == stop - first and all(p & 1 for p in pages)
        if resident and groups and groups[-1][2] and len(groups[-1][1]) < group_size:
            groups[-1][1].append(block)
        else:
            groups.append((i, [block], resident))

    prefetch = ordinary_prefetch or transformer_options.get("block_streaming") is True or group_size > 0
    queue = make_prefetch_queue([group for _, group, _ in groups], device, transformer_options) if prefetch else None
    enable_graph = bool(group_size and queue is not None)

    def signature(value):
        if isinstance(value, torch.Tensor):
            return (value.device, value.dtype, tuple(value.shape), value.stride(), value.data_ptr())
        if isinstance(value, (list, tuple)):
            return tuple(signature(v) for v in value)
        return value

    inputs_key = signature(graph_inputs) if enable_graph else None
    missing = object()
    previous = transformer_options.get("_block_prefetch", missing)
    transformer_options["_block_prefetch"] = prefetch
    try:
        for start, group, _ in groups:
            dinkster_inference.model_management.throw_exception_if_processing_interrupted()

            def run():
                for i, block in enumerate(group, start):
                    core(i, block, enable_graph)

            prefetch_queue_pop(queue, device, group[0], dtype, core=run, enable_graph=enable_graph,
                               malloc_scope="block", graph_key=(tuple(id(b) for b in group), inputs_key))
        prefetch_queue_pop(queue, device, None, malloc_scope="block")
        dinkster_inference.model_management.throw_exception_if_processing_interrupted()
    finally:
        if previous is missing:
            transformer_options.pop("_block_prefetch", None)
        else:
            transformer_options["_block_prefetch"] = previous
