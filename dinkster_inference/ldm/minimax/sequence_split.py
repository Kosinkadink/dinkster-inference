"""Split H3's packed rows, leaving the token refiner and final layer on the caller."""

import threading

import torch

from dinkster_inference import model_management, model_prefetch, memory_reservations, patcher_extension
from dinkster_inference.ldm.modules import sequence_split
from dinkster_inference.ldm.modules.sequence_exchange import _shares
from dinkster_inference.ldm.modules.sequence_split import SplitRefused

RUN = "minimax_h3_sequence_split"
_CAPTURE_LOCK = threading.Lock()


def _post_exchange(block, x, t_emb, segments, rope, options):
    """Capture only the rank-local tail, with no peer-visible graph allocations."""
    from dinkster_inference.ldm.minimax import model

    state = model_prefetch._graph_state()
    # Job ownership supplies stream completion before bindings or graphs go away.
    # The resident layout must have been selected at load, not added after it.
    if (state.job is None or type(block) is not model.DiTBlock or x.device.type != "cuda"
            or torch.is_grad_enabled() or model_management.in_training
            or model_prefetch.args.disable_cuda_graphs
            or not model_prefetch.diffusion_graphs_enabled()
            or not model_prefetch.diffusion_graph_layout_compatible([block])
            or not sequence_split._on_device([block], x.device)
            or any(type(row) is not int for _, _, row in segments)
            or any(options.get(name) for name in ("patches", "callbacks", "hooks",
                                                  "context_window_mapping", "context_handler",
                                                  "seamless_tiling", "torus", "distributed", "sequence_parallel"))):
        return None
    wrappers = options.get("wrappers", {})
    if wrappers:
        run = options.get(RUN)
        if (type(run) is not sequence_split.SequenceRun or type(run.split) is not SequenceSplit
                or run.split.mode != "ring"):
            return None
        kind = patcher_extension.WrappersMP.CALC_COND_BATCH
        if (not isinstance(wrappers, dict) or set(wrappers) != {kind}
                or not isinstance(wrappers[kind], dict) or set(wrappers[kind]) != {RUN}):
            return None
        owned = wrappers[kind][RUN]
        # Accept the sampler registration only for this active split, never its name alone.
        if (not isinstance(owned, (list, tuple)) or len(owned) != 1
                or getattr(owned[0], "__self__", None) is not run.split
                or getattr(owned[0], "__func__", None) is not sequence_split.SequenceSplit.calc_cond_batch):
            return None
    recorder = model_prefetch.MALLOC_GRAPHS.get(threading.get_ident())
    if recorder is not None and recorder._comfy_active:
        return None
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return None
    hooks = torch.nn.modules.module
    if hooks._global_forward_hooks or hooks._global_forward_pre_hooks:
        return None
    modules = tuple(block.modules())
    if any(module._forward_hooks or module._forward_pre_hooks
           or "forward" in module.__dict__
           or getattr(module, "_dynamic_hook_adapters", None) is not None
           or any(getattr(module, name + "_function", ()) for name in ("weight", "bias"))
           or (hasattr(module, "_v") and getattr(module, "_v_signature", None) is None)
           for module in modules):
        return None
    # Stable placement cannot prove that versionless weights are unchanged.
    # Refuse before attention so fallback never repeats the Ring exchange.
    if model_prefetch._graph_weights([block], require_versions=True) is None:
        return None
    model_management.throw_exception_if_processing_interrupted()
    model_prefetch.ensure_device_available(x.device)
    stream = model_management.current_stream(x.device)
    state.devices.add(x.device)
    state.job.queues_on(stream)
    signatures = model_prefetch.fault_graph_blocks(block, [block._v_block])
    if signatures is None:
        return None

    # All of these operations, including Ring's final peer reads, remain eager.
    h, gates = block.prepare(x, t_emb, segments)
    attended = block.attn.attend(h, rope, options)
    live = (x, attended, *gates)
    shape = tuple((value.shape, value.stride(), value.dtype, value.device) for value in live)
    resources = state.resources
    bindings = resources.h3_post_bindings.get(x.device)
    if bindings is not None and bindings["shape"] != shape:
        # Destroy every graph referencing the old shared addresses before replacement.
        for root, entry in list(state.graphs.items()):
            if entry.get("h3_post") and entry["device"] == x.device:
                model_prefetch._drop_graph(root)
        resources.h3_post_bindings.pop(x.device)
        bindings = None
    if bindings is None:
        bindings = {"shape": shape, "inputs": tuple(torch.empty_like(value) for value in live),
                    "pool": torch.cuda.graph_pool_handle()}
        resources.h3_post_bindings[x.device] = bindings
    fixed = bindings["inputs"]
    # New forwards and blocks refresh every captured input, even at unchanged pointers.
    for target, value in zip(fixed, live):
        target.copy_(value)
    python_key = (id(bindings), tuple(segments), block.finish, model._mod_gate, model._mod_scale_shift,
                  model.MLP_CHUNK_TOKENS, block.norm2.eps,
                  tuple((type(module), type(module).forward) for module in modules))
    key = (python_key, model_prefetch._graph_weights([block]))
    entry = state.graphs.get(block)
    if entry is not None and (not entry.get("ready") or entry.get("key") != key
                              or not entry.get("h3_post")
                              or not all(model_prefetch.dinkster_aimdo.model_vbar.vbar_signature_compare(a, b)
                                         for a, b in zip(signatures, entry["signatures"]))):
        model_prefetch._drop_graph(block)
        entry = None
    if entry is None:
        capture_stream = model_prefetch.GRAPH_CAPTURE_STREAMS.get(x.device)
        if capture_stream is None:
            capture_stream = torch.cuda.Stream(device=x.device)
            model_prefetch.GRAPH_CAPTURE_STREAMS[x.device] = capture_stream
            state.job.queues_on(capture_stream)
        capture_stream.wait_stream(stream)
        with torch.cuda.stream(capture_stream):
            # Warm libraries before entering capture, then restore the mutated residual.
            block.finish(fixed[0], block.attn.out_proj(fixed[1]), fixed[2:], segments)
            fixed[0].copy_(x)
        stream.wait_stream(capture_stream)
        model_management.synchronize()
        graph = torch.cuda.CUDAGraph()
        entry = {"graph": graph, "device": x.device, "owner": resources, "ready": False,
                 "key": key, "signatures": signatures, "h3_post": True}
        state.graphs[block] = entry
        # CUDA's async allocator admits one capture in the process at a time.
        # No exchange or peer wait is inside this lock or the captured tail.
        with _CAPTURE_LOCK, memory_reservations.cuda_graph_capture(x.device):
            with torch.cuda.graph(graph, pool=bindings["pool"], stream=capture_stream,
                                  capture_error_mode="thread_local"):
                block.finish(fixed[0], block.attn.out_proj(fixed[1]), fixed[2:], segments)
        stream.wait_stream(capture_stream)
        entry["key"] = (python_key, model_prefetch._graph_weights([block]))
        entry["ready"] = True
    model_management.throw_exception_if_processing_interrupted()
    with memory_reservations.cuda_graph_replay(x.device):
        entry["graph"].replay()
    x.copy_(fixed[0])
    return x


class _Packed(sequence_split.BlockGroup):
    final_group = True

    def __init__(self, run, args):
        bounds = _shares(args["img"].shape[0], len(run.devices))
        super().__init__(run, args, [model.blocks for model in run.models], {"img": bounds}, 0)
        if (run.split.mode == "ring" and self.group_jobs and run.turns
                and args["transformer_options"].get("sequence_post_graphs") is True):
            for options in self.options:
                options["_h3_post_exchange"] = _post_exchange

    def take(self, rank, device, args):
        start, stop = self.bounds["img"][rank]
        segments = []
        for a, b, row in args["mod_segments"]:
            low, high = max(a, start), min(b, stop)
            if low >= high:
                continue
            if isinstance(row, torch.Tensor):
                row = row[low - a:high - a].to(device)
            segments.append((low - start, high - start, row))
        return {"t_emb": args["t_emb"].to(device), "mod_segments": segments,
                "rope_freqs": args["rope_freqs"][:, start:stop].to(device)}

    def peer(self, block, local, options):
        return {"img": block(local["img"], local["t_emb"], local["mod_segments"], local["rope_freqs"],
                             transformer_options=options)}


class SequenceSplit(sequence_split.SequenceSplit):
    key = RUN
    group = _Packed


def split_sequence(model, mode="ulysses", partial=None, update=None, *, attend=None, kernel=None):
    """Clone a multi-device patcher and return it with its H3 sequence dispatch record."""
    from dinkster_inference.ldm.minimax.model import MiniMaxH3Model

    split = SequenceSplit(mode, partial, update, attend, kernel=kernel)
    diffusion_model = model.get_model_object("diffusion_model")
    if not isinstance(diffusion_model, MiniMaxH3Model):
        raise SplitRefused(f"{type(diffusion_model).__name__} is not a MiniMax-H3 model")
    return split.install(model, {"double_block": diffusion_model.blocks})
