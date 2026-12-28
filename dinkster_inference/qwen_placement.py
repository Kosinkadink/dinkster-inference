"""Resident dense Qwen ranges using the shared planner and existing forward.

This is an execution-scoped adapter, not a Qwen allocator or a streaming path.
Room includes weights and live KV, after the admitted workspace allowance.
CPU indices are logical ranks for CPU contract checks, not separate devices.
"""

import contextlib
import contextvars
import copy
import functools
import inspect
import math
import time
from types import SimpleNamespace

import torch

from dinkster_inference import (
    memory_management,
    memory_reservations,
    model_management,
    model_patcher,
)
from dinkster_inference.block_placement import PlacementRefused, plan_spans
from dinkster_inference.model_state import ModelState
from dinkster_inference.text_encoders import llama


class _RangeGenerate(llama.BaseGenerate):
    """Request-local KV under placement admission, with portable CPU snapshots.

    ModelState owns only the consumed prefix, never resident device storage or
    uninitialized capacity. Reopening can use different range boundaries and
    the tuple or fixed-KV implementation without changing the saved layout.
    """

    def __init__(self, placed, state):
        self.model = placed.model
        self.logits = placed.logits
        self.state = state

    def load_generation_cache(self, caches, model_state, device, generator):
        state = model_state.metadata
        tensors = model_state.tensors
        if not tensors and "qwen_ranges" not in state and "length" not in state:
            return caches, caches
        length = state.get("length")
        if state.get("qwen_ranges") != 1 or type(length) is not int or length < 1:
            raise ValueError("Not a dense Qwen range generation snapshot")
        expected = {}
        for index, cache in enumerate(caches):
            key = (
                cache.key.transpose(1, 2)
                if isinstance(cache, llama.FixedKV)
                else cache[0]
            )
            for name in ("key", "value"):
                expected[f"layers.{index}.{name}"] = (
                    key.shape[0],
                    key.shape[1],
                    length,
                    key.shape[3],
                )
        if tensors.keys() != expected.keys() or any(
            tensor.shape != expected[name] or tensor.dtype != self.model.dtype
            for name, tensor in tensors.items()
        ):
            raise ValueError(
                "Qwen snapshot KV geometry or dtype does not match this generation"
            )
        for index, cache in enumerate(caches):
            fixed = isinstance(cache, llama.FixedKV)
            key, value = (
                (cache.key.transpose(1, 2), cache.value.transpose(1, 2))
                if fixed
                else cache[:2]
            )
            key[:, :, :length].copy_(tensors[f"layers.{index}.key"])
            value[:, :, :length].copy_(tensors[f"layers.{index}.value"])
            if fixed:
                cache.index = length
                cache.position.fill_(length)
                cache.seqlen.fill_(length)
            else:
                caches[index] = (key, value, length)
        if generator is not None and "rng" in state:
            generator.set_state(torch.tensor(state["rng"], dtype=torch.uint8))
        return caches, caches

    def save_generation_state(self, state, caches, ids, generator, capacity, position):
        length = self.model.get_past_len(caches)
        tensors = {}
        for index, cache in enumerate(caches):
            key, value = (
                (cache.key.transpose(1, 2), cache.value.transpose(1, 2))
                if isinstance(cache, llama.FixedKV)
                else cache[:2]
            )
            for name, tensor in (("key", key), ("value", value)):
                tensors[f"layers.{index}.{name}"] = (
                    tensor[:, :, :length]
                    .detach()
                    .to(device="cpu", copy=True, memory_format=torch.contiguous_format)
                )
        state.update(
            qwen_ranges=1,
            length=length,
            capacity=capacity,
            pending=ids[-1:],
            position=position,
            penalty_tokens=sorted(set(state.get("penalty_tokens", []) + ids)),
        )
        if generator is not None:
            state["rng"] = generator.get_state().tolist()
        else:
            state.pop("rng", None)
        self.state._values = ModelState(tensors, state)._values


class _StepReplay:
    """One public generate call's shard graphs, never model-owned KV."""

    def __init__(self, placement):
        self.placement = placement
        self.ranges = {}
        self.failed = False

    def close(self):
        error = None
        try:
            for replay in self.ranges.values():
                try:
                    replay.close()
                except BaseException as current:
                    error = current
        finally:
            self.ranges.clear()
        if error is not None:
            raise error

    def run_range(self, span, view, embeds, caches, attention_mask, position_ids):
        if not self.placement.replay_enabled or self.failed:
            self.close()
            return None
        if span.first not in self.ranges:
            self.ranges[span.first] = _RangeReplay(self.placement, span.device, view)
        replay = self.ranges[span.first]
        try:
            result = replay.run(embeds, caches, attention_mask, position_ids)
            if replay.failed:
                self.failed = True
                self.close()
            return result
        except BaseException:
            self.failed = True
            self.close()
            raise


class _RangeReplay:
    """Capture only the existing local forward, after its input transfer."""

    def __init__(self, placement, device, view):
        self.placement, self.device, self.view = placement, device, view
        self.graph = self.input = self.output = self.caches = self.signature = None
        self.failed = False

    def close(self):
        try:
            if self.graph is not None:
                try:
                    torch.cuda.current_stream(self.device).synchronize()
                finally:
                    self.graph.reset()
        finally:
            if self.graph is not None and self.signature is not None:
                self.placement.replay_stats["live_graphs"] -= 1
            self.graph = self.input = self.output = self.caches = self.signature = None

    def run(self, embeds, caches, attention_mask, position_ids):
        placement = self.placement
        reason = None
        if not placement.replay_enabled or self.failed:
            reason = "disabled"
        elif self.device.type != "cuda":
            reason = "requires one resident CUDA owner"
        elif model_management.args.disable_cuda_graphs or torch.is_grad_enabled():
            reason = "graphs disabled or autograd enabled"
        elif attention_mask is not None or position_ids is not None:
            reason = "explicit mask or positions"
        elif embeds.shape[:2] != (1, 1) or embeds.dtype not in (
            torch.bfloat16,
            torch.float16,
        ):
            reason = "requires batch-one half-precision decode"
        elif not caches or any(
            type(cache) is not llama.FixedKV
            or cache.index < 1
            or cache.storage is not None
            for cache in caches
        ):
            reason = "requires resident plain fixed KV after prefill"
        elif any(
            cache.position is not caches[0].position
            or cache.seqlen is not caches[0].seqlen
            for cache in caches
        ):
            reason = "fixed KV counters are not shared within the range"
        if reason is not None:
            self.close()
            reasons = placement.replay_stats["fallbacks"]
            reasons[reason] = reasons.get(reason, 0) + 1
            return None

        signature = (
            tuple(embeds.shape),
            embeds.dtype,
            embeds.device,
            tuple(
                (
                    id(cache),
                    cache.key.data_ptr(),
                    cache.value.data_ptr(),
                    cache.position.data_ptr(),
                    cache.seqlen.data_ptr(),
                    tuple(cache.key.shape),
                )
                for cache in caches
            ),
        )
        with torch.cuda.device(self.device):
            if self.graph is not None and signature != self.signature:
                self.close()
            if self.graph is None:
                # Setup may write the next, unconsumed KV slot, but never a prefix
                # slot. Restore both host indices and device counters before the
                # real step, including on a failed capture followed by eager.
                indices = [cache.index for cache in caches]
                position, seqlen = caches[0].position.clone(), caches[0].seqlen.clone()
                stream = None
                started = time.perf_counter()

                def restore():
                    for cache, index in zip(caches, indices):
                        cache.index = index
                    caches[0].position.copy_(position)
                    caches[0].seqlen.copy_(seqlen)

                try:
                    self.input = torch.empty_like(embeds)
                    self.input.copy_(embeds)
                    self.caches = tuple(caches)
                    stream = torch.cuda.Stream(device=self.device)
                    # A failed setup may leave work off the calling stream.
                    memory_reservations.current().queues_on(stream)
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(2):
                            self.view(
                                None,
                                embeds=self.input,
                                past_key_values=caches,
                                position_ids=caches[0].seqlen.view(1, 1),
                            )
                            placement.replay_stats["setup_forwards"] += 1
                            restore()
                    stream.synchronize()
                    placement.replay_stats["warmup_seconds"] += (
                        time.perf_counter() - started
                    )
                    started = time.perf_counter()
                    self.graph = torch.cuda.CUDAGraph()
                    with (
                        memory_reservations.cuda_graph_capture(self.device),
                        torch.cuda.graph(self.graph, stream=stream),
                    ):
                        # RoPE reads the device-side length BEFORE the existing
                        # forward prepares its shared position/seqlen counters.
                        self.output = self.view(
                            None,
                            embeds=self.input,
                            past_key_values=caches,
                            position_ids=caches[0].seqlen.view(1, 1),
                        )[0]
                    stream.synchronize()
                    placement.replay_stats["capture_seconds"] += (
                        time.perf_counter() - started
                    )
                    self.signature = signature
                    placement.replay_stats["captures"] += 1
                    placement.replay_stats["live_graphs"] += 1
                    counts = placement.replay_stats["captures_by_device"]
                    counts[str(self.device)] = counts.get(str(self.device), 0) + 1
                except memory_reservations.AdmissionRefused:
                    # Target exclusion also forbids eager fallback. The request
                    # owner releases every shard graph before propagating it.
                    raise
                except RuntimeError as error:
                    # No replay has run. Roll back setup, release the graph, and
                    # let the unchanged eager forward consume this token once.
                    if stream is not None:
                        stream.synchronize()
                    self.failed = True
                    placement.replay_stats["capture_failures"] += 1
                    placement.replay_stats["capture_error"] = str(error)
                    self.close()
                finally:
                    restore()
                if self.failed:
                    return None
            with memory_reservations.cuda_graph_replay(self.device):
                self.input.copy_(embeds)
                self.graph.replay()
            # The captured kernels prepared device counters. Python advance()
            # did not replay, so account for this token exactly once here.
            for cache in caches:
                cache.advance(1)
            placement.replay_stats["replays"] += 1
            counts = placement.replay_stats["replays_by_device"]
            counts[str(self.device)] = counts.get(str(self.device), 0) + 1
            return self.output, None, list(caches)


def validate_qwen_source(model, source):
    """Raise PlacementRefused before unloading an ineligible generation source.

    This does not claim the source or promise device capacity. Placement repeats
    the check under its exclusive claim before unloading the source and clones.
    """
    if type(model) not in (llama.Qwen3_06B, llama.Qwen3_4B, llama.Qwen3_8B):
        raise PlacementRefused(
            "range execution supports dense text Qwen3 wrappers only"
        )
    if not any(module is model for module in source.model.modules()):
        raise PlacementRefused("source patcher does not own the Qwen model")
    if (
        source.patches
        or source.weight_wrapper_patches
        or source.hook_patches
        or source.forced_hooks
        or source.current_hooks
        or source.injections
        or source.additional_models
        or getattr(source.model, "comfy_writable", False)
        or source.attachments
        or source.hook_patches_backup
        or source.hook_backup
        or any(source.callbacks.values())
        or any(source.wrappers.values())
        or any(
            k != "manual_cast_dtype" or v != torch.float32
            for k, v in source.object_patches.items()
        )
        or source.model_options != {"transformer_options": {}}
    ):
        raise PlacementRefused("Qwen ranges require an unpatched read-only source")
    if not source.is_dynamic():
        return
    if model.model.graph_dynamic_vbar_blocks:
        raise PlacementRefused(
            "range execution does not accept an already graphed model"
        )
    for original in model.model.modules():
        if (
            original._forward_hooks
            or original._forward_pre_hooks
            or original._backward_hooks
            or original._buffers
            or "forward" in vars(original)
            or getattr(original, "weight_function", None)
            or getattr(original, "bias_function", None)
            or getattr(original, "weight_lowvram_function", None)
            or getattr(original, "bias_lowvram_function", None)
        ):
            raise PlacementRefused(
                "dynamic ranges require ordinary dense Qwen modules without hooks"
            )
        if any(
            type(p) is not torch.nn.Parameter or not p.is_floating_point()
            for p in original.parameters(recurse=False)
        ):
            raise PlacementRefused("dynamic ranges require dense floating weights")


def _dynamic_core(model):
    # Slots, pin stacks and CombinedLinear groups belong to modules, not to
    # their backing tensors. Build only the structure, never another checkpoint.
    core = model.model
    operations = SimpleNamespace(
        Linear=type(core.layers[0].self_attn.o_proj), Embedding=type(core.embed_tokens)
    )
    private = llama.Llama2_(
        core.config, device="meta", dtype=model.dtype, ops=operations
    )
    for name, original in core.named_modules():
        target = private.get_submodule(name)
        if type(target) is not type(original):
            raise PlacementRefused("dynamic ranges require ordinary dense Qwen modules")
        target.training = original.training
        for key, parameter in original.named_parameters(recurse=False):
            setattr(target, key, parameter)
            dtype = key + "_comfy_model_dtype"
            setattr(target, dtype, getattr(original, dtype, parameter.dtype))
    return private


def _dynamic_bytes(root):
    # The slot may be wider than its checkpoint. Cover either a forced load
    # or an aligned cast without duplicating the patcher's staging policy.
    total = 0
    for module in root.modules():
        for name, weight in module.named_parameters(recurse=False):
            dtype = getattr(module, name + "_comfy_model_dtype", None) or weight.dtype
            geometry = memory_management.TensorGeometry(weight.shape, dtype)
            total += max(weight.nbytes, memory_management.vram_aligned_size(geometry))
    return total


class QwenRanges(torch.nn.Module):
    """Orchestrates shallow views; each view runs Llama2_.forward unchanged.

    A tied vocabulary projection shares the embedding owner's one weight.
    Its head owner defaults to that device; a conflicting owner is refused.
    """

    def __init__(
        self,
        model,
        devices,
        capacity,
        batch=1,
        counts=None,
        shares=None,
        room=None,
        embedding_device=None,
        head_device=None,
        fixed_kv=False,
        replay=False,
        workspace=None,
        source_patcher=None,
    ):
        super().__init__()
        if type(model) not in (llama.Qwen3_06B, llama.Qwen3_4B, llama.Qwen3_8B):
            raise PlacementRefused(
                "range execution supports dense text Qwen3 wrappers only"
            )
        core = model.model
        if core.norm is None or hasattr(core, "lm_head") != core.config.lm_head:
            raise PlacementRefused(
                "range execution requires a final norm and a head matching config.lm_head"
            )
        tied = not core.config.lm_head
        if core.graph_dynamic_vbar_blocks:
            raise PlacementRefused(
                "range execution does not accept an already graphed model"
            )
        if any(value.device.type != "cpu" for value in model.parameters()):
            raise PlacementRefused(
                "supply an unloaded CPU model; ModelPatcher loads each range"
            )
        dynamic = source_patcher is not None and source_patcher.is_dynamic()
        if dynamic:
            if replay:
                raise PlacementRefused(
                    "graph replay is unavailable for dynamic Qwen ranges"
                )
            core = _dynamic_core(model)
        elif any(getattr(module, "_v", None) is not None for module in model.modules()):
            raise PlacementRefused(
                "detach existing dynamic placement before assigning Qwen ranges"
            )
        self.devices = [torch.device(device) for device in devices]
        if not self.devices or len(set(self.devices)) != len(self.devices):
            raise PlacementRefused("range devices must be nonempty and distinct")
        if any(
            device.type not in ("cpu", "cuda")
            or (device.type == "cuda" and device.index is None)
            for device in self.devices
        ):
            raise PlacementRefused("use CPU ranks or explicitly indexed CUDA devices")
        self.embedding_device = (
            torch.device(embedding_device)
            if embedding_device is not None
            else self.devices[0]
        )
        self.head_device = (
            torch.device(head_device)
            if head_device is not None
            else self.embedding_device
            if tied
            else self.devices[-1]
        )
        if (
            self.embedding_device not in self.devices
            or self.head_device not in self.devices
        ):
            raise PlacementRefused(
                "embedding and head owners must be participating devices"
            )
        if tied and self.head_device != self.embedding_device:
            raise PlacementRefused(
                "tied embeddings and head must share one device owner"
            )
        if (
            type(batch) is not int
            or batch < 1
            or type(capacity) is not int
            or not 1 <= capacity <= core.config.max_position_embeddings
        ):
            raise PlacementRefused(
                "positive batch and capacity within the model context are required"
            )
        self.capacity, self.batch, self.dtype = capacity, batch, model.dtype
        self.fixed_kv = core.fixed_kv or fixed_kv
        self.replay_enabled = replay
        self._request = contextvars.ContextVar("qwen_replay_request", default=None)
        self.replay_stats = {
            "requested": replay,
            "fixed_kv": self.fixed_kv,
            "captures": 0,
            "replays": 0,
            "eager": 0,
            "setup_forwards": 0,
            "warmup_seconds": 0.0,
            "capture_seconds": 0.0,
            "captures_by_device": {},
            "replays_by_device": {},
            "capture_failures": 0,
            "live_graphs": 0,
            "fallbacks": {},
        }
        self.config = copy.copy(core.config)
        self.graph_dynamic_vbar_blocks = False
        weight_bytes = _dynamic_bytes if dynamic else model_management.module_size
        self.layer_bytes = [weight_bytes(layer) for layer in core.layers]
        self.kv_layer_bytes = (
            2
            * batch
            * capacity
            * core.config.num_key_value_heads
            * core.config.head_dim
            * self.dtype.itemsize
        )
        outside = [0] * len(self.devices)
        outside[self.devices.index(self.embedding_device)] += weight_bytes(
            core.embed_tokens
        )
        outside[self.devices.index(self.head_device)] += weight_bytes(core.norm)
        if not tied:
            outside[self.devices.index(self.head_device)] += weight_bytes(core.lm_head)
        floor = math.ceil(model_management.minimum_inference_memory())
        if workspace is None:
            workspace = [floor] * len(self.devices)
        if len(workspace) != len(self.devices) or any(
            type(value) is not int or value < 0 for value in workspace
        ):
            raise PlacementRefused(
                "workspace needs one nonnegative byte count per device"
            )
        workspace = [max(floor, value) for value in workspace]
        if room is not None and (
            len(room) != len(self.devices)
            or any(type(value) is not int or value < 0 for value in room)
        ):
            raise PlacementRefused("room needs one nonnegative byte count per device")
        # A supplied room can tighten the plan, never spend another job's claim.
        have = [
            max(
                0,
                int(
                    memory_reservations.unreserved(
                        torch.device("cpu") if device.type == "cpu" else device,
                        unloadable=True,
                    )
                )
                - reserve,
            )
            for device, reserve in zip(self.devices, workspace)
        ]
        room = (
            have if room is None else [min(cap, free) for cap, free in zip(room, have)]
        )
        self.room = room
        if any(free < extra for free, extra in zip(room, outside)):
            raise PlacementRefused(
                "embedding or head weights exceed their owner's room"
            )
        counters = batch * 12 if self.fixed_kv else 0
        available = [
            max(0, free - extra - counters) for free, extra in zip(room, outside)
        ]
        # A layer's live KV cannot be evicted like its weights. Plan the combined
        # resident cost through the shared planner, without a second cut policy.
        sizes = [weight + self.kv_layer_bytes for weight in self.layer_bytes]
        self.spans = plan_spans(
            sizes, self.devices, counts=counts, shares=shares, room=available
        )
        for span in self.spans:
            free = available[self.devices.index(span.device)]
            if span.bytes > free:
                raise PlacementRefused(
                    f"Qwen streamed range {span.first}:{span.last} needs {span.bytes - free} more bytes on {span.device}; "
                    "shared Qwen weight staging with protected layer-local KV is not implemented"
                )
        self.counter_bytes = [
            counters if any(span.device == device for span in self.spans) else 0
            for device in self.devices
        ]
        self.outside_bytes = [
            weight + counter for weight, counter in zip(outside, self.counter_bytes)
        ]
        self.kv_bytes = [
            sum(
                (span.last - span.first) * self.kv_layer_bytes
                for span in self.spans
                if span.device == device
            )
            for device in self.devices
        ]
        self.workspace_bytes = [
            reserve if outside[index] or self.kv_bytes[index] else 0
            for index, reserve in enumerate(workspace)
        ]
        self.working_bytes = [
            kv + counter + reserve
            for kv, counter, reserve in zip(
                self.kv_bytes, self.counter_bytes, self.workspace_bytes
            )
        ]
        self.groups = torch.nn.ModuleList(torch.nn.Module() for _ in self.devices)
        self.ranges = []
        for span in self.spans:
            view = copy.copy(core)
            view._modules = dict(core._modules)
            view.config = copy.copy(core.config)
            view.config.num_hidden_layers = span.last - span.first
            view.fixed_kv = self.fixed_kv
            view.layers = torch.nn.ModuleList(core.layers[span.first : span.last])
            view.norm = None
            del view._modules["embed_tokens"]
            view._modules.pop("lm_head", None)
            self.groups[self.devices.index(span.device)].body = view
            self.ranges.append((span, view))
        self.groups[
            self.devices.index(self.embedding_device)
        ].embed_tokens = core.embed_tokens
        self.groups[self.devices.index(self.head_device)].norm = core.norm
        if not tied:
            self.groups[self.devices.index(self.head_device)].lm_head = core.lm_head
        patcher_type = (
            model_patcher.ModelPatcherDynamic if dynamic else model_patcher.ModelPatcher
        )
        self.weight_bytes = [weight_bytes(group) for group in self.groups]
        self.patchers = [
            patcher_type(
                group,
                torch.device("cpu") if device.type == "cpu" else device,
                torch.device("cpu"),
                size=size,
                fast_disk=source_patcher.fast_disk if dynamic else False,
            )
            for device, group, size in zip(self.devices, self.groups, self.weight_bytes)
            if len(group._modules)
        ]
        self.transfers = {}
        self.host_staged_transfers = 0
        self.range_calls = [0] * len(self.spans)
        self.active = False

    @property
    def embed_tokens(self):
        return self.groups[self.devices.index(self.embedding_device)].embed_tokens

    @property
    def lm_head(self):
        return self.groups[self.devices.index(self.head_device)].lm_head

    get_past_len = llama.Llama2_.get_past_len

    def describe(self):
        return {
            "spans": [
                {
                    "device": str(span.device),
                    "first": span.first,
                    "last": span.last,
                    "weight_bytes": sum(self.layer_bytes[span.first : span.last]),
                    "kv_bytes": (span.last - span.first) * self.kv_layer_bytes,
                    "calls": calls,
                }
                for span, calls in zip(self.spans, self.range_calls)
            ],
            "embedding_device": str(self.embedding_device),
            "head_device": str(self.head_device),
            "room": self.room,
            "outside_bytes": self.outside_bytes,
            "memory": [
                {
                    "device": str(device),
                    "weight_bytes": weight,
                    "kv_bytes": kv,
                    "counter_bytes": counter,
                    "workspace_bytes": workspace,
                    "working_bytes": working,
                }
                for device, weight, kv, counter, workspace, working in zip(
                    self.devices,
                    self.weight_bytes,
                    self.kv_bytes,
                    self.counter_bytes,
                    self.workspace_bytes,
                    self.working_bytes,
                )
            ],
            "replay": copy.deepcopy(self.replay_stats),
            "host_staged_transfers": self.host_staged_transfers,
            "transfers": [
                {"source": source, "target": target, "kind": kind, "bytes": value}
                for (source, target, kind), value in self.transfers.items()
            ],
        }

    def _move(self, tensor, source, target, kind):
        if tensor is None or source == target:
            return tensor
        if (
            source.type == target.type == "cuda"
            and not torch.cuda.can_device_access_peer(source, target)
        ):
            # Both copies are blocking: the producer completes before the host
            # read, and the consumer sees the completed upload before capture.
            tensor = tensor.to("cpu")
            self.host_staged_transfers += 1
        moved = tensor.to(target, copy=True)
        key = (str(source), str(target), kind)
        self.transfers[key] = (
            self.transfers.get(key, 0) + tensor.numel() * tensor.element_size()
        )
        return moved

    def init_kv_cache(self, batch, capacity, device, dtype):
        if not self.active:
            raise PlacementRefused("Qwen ranges must be loaded before initializing KV")
        if (
            not 1 <= batch <= self.batch
            or not 1 <= capacity <= self.capacity
            or dtype != self.dtype
        ):
            raise PlacementRefused(
                "generation exceeds the planned batch, KV capacity or dtype"
            )
        # Each range gets its own shared position/seqlen, rather than preparing
        # the first range's plain FixedKV counters once again on every device.
        return [
            cache
            for span, view in self.ranges
            for cache in view.init_kv_cache(batch, capacity, span.device, dtype)
        ]

    def forward(
        self,
        x=None,
        attention_mask=None,
        *,
        embeds=None,
        past_key_values=None,
        position_ids=None,
        input_ids=None,
        embeds_info=None,
        intermediate_output=None,
        final_layer_norm_intermediate=True,
        num_tokens=None,
        dtype=None,
        **kwargs,
    ):
        if not self.active:
            raise PlacementRefused("Qwen ranges are outside their execution scope")
        if kwargs or embeds_info:
            raise PlacementRefused(
                "range execution supports dense text without multimodal or custom options"
            )
        if past_key_values is not None and intermediate_output is not None:
            raise PlacementRefused("intermediate range outputs require a cache-free encoding call")
        if embeds is None:
            if x is None:
                raise PlacementRefused("supply token IDs or embeddings")
            x = self._move(x, x.device, self.embedding_device, "tokens")
            embeds = self.embed_tokens(x)
        if (
            embeds.ndim != 3
            or not 1 <= embeds.shape[0] <= self.batch
            or not 1 <= embeds.shape[1] <= self.capacity
            or embeds.dtype != self.dtype
        ):
            raise PlacementRefused(
                "embeddings exceed the planned batch, context or dtype"
            )
        source = self.embedding_device
        if embeds.device != torch.device("cpu" if source.type == "cpu" else source):
            raise PlacementRefused("supply embeddings on the declared embedding owner")
        caches = past_key_values
        if caches is not None:
            if len(caches) != self.config.num_hidden_layers:
                raise PlacementRefused("KV needs one cache per assigned Qwen layer")
            indices = []
            counter_owners = {}
            for span, _ in self.ranges:
                for cache in caches[span.first : span.last]:
                    if type(cache) is llama.FixedKV:
                        key, value, index, length = (
                            cache.key,
                            cache.value,
                            cache.index,
                            cache.key.shape[1],
                        )
                        for counter in (cache.position, cache.seqlen):
                            owner = counter_owners.setdefault(id(counter), span.device)
                            if owner != span.device:
                                raise PlacementRefused(
                                    "fixed-KV counters must be local to a range"
                                )
                    elif isinstance(cache, tuple) and len(cache) == 3:
                        key, value, index = cache
                        length = key.shape[2]
                    else:
                        raise PlacementRefused(
                            "range execution needs existing tuple or plain FixedKV caches"
                        )
                    expected = (
                        torch.device("cpu")
                        if span.device.type == "cpu"
                        else span.device
                    )
                    if key.device != expected or value.device != expected:
                        raise PlacementRefused("KV is not resident beside its layer")
                    shape = (
                        (
                            embeds.shape[0],
                            length,
                            self.config.num_key_value_heads,
                            self.config.head_dim,
                        )
                        if type(cache) is llama.FixedKV
                        else (
                            embeds.shape[0],
                            self.config.num_key_value_heads,
                            length,
                            self.config.head_dim,
                        )
                    )
                    if (
                        tuple(key.shape) != shape
                        or tuple(value.shape) != shape
                        or key.dtype != self.dtype
                        or value.dtype != self.dtype
                        or index < 0
                    ):
                        raise PlacementRefused(
                            "KV shape, dtype or position does not match the planned layer"
                        )
                    if index + embeds.shape[1] > length or length > self.capacity:
                        raise PlacementRefused(
                            "forward would exceed its planned KV storage"
                        )
                    indices.append(index)
            if len(set(indices)) != 1:
                raise PlacementRefused(
                    "Qwen layer KV positions must agree before the forward"
                )
        result = self._forward_ranges(
            embeds, caches, attention_mask, position_ids,
            intermediate_output, final_layer_norm_intermediate,
        )
        for rank in range(len(self.ranges)):
            self.range_calls[rank] += 1
        return result

    def _forward_ranges(self, embeds, caches, attention_mask, position_ids,
                        intermediate_output=None, final_layer_norm_intermediate=True):
        source = self.embedding_device
        next_caches = []
        intermediate = None
        collected = []
        count = self.config.num_hidden_layers
        if isinstance(intermediate_output, int) and intermediate_output < 0:
            intermediate_output += count
        session = self._request.get()
        for span, view in self.ranges:
            embeds = self._move(embeds, source, span.device, "hidden")
            mask = self._move(
                attention_mask,
                attention_mask.device if attention_mask is not None else source,
                span.device,
                "mask",
            )
            positions = self._move(
                position_ids,
                position_ids.device if position_ids is not None else source,
                span.device,
                "positions",
            )
            cache = None if caches is None else caches[span.first : span.last]
            local_output = None
            if intermediate_output == "all":
                local_output = "all"
            elif isinstance(intermediate_output, list):
                local_output = [index - span.first for index in intermediate_output
                                if span.first <= index < span.last or (index == count and span.last == count)]
                local_output = local_output or None
            elif isinstance(intermediate_output, int) and span.first <= intermediate_output < span.last:
                local_output = intermediate_output - span.first
            with (
                torch.cuda.device(span.device)
                if span.device.type == "cuda"
                else contextlib.nullcontext()
            ):
                result = (
                    session.run_range(span, view, embeds, cache, mask, positions)
                    if session is not None and intermediate_output is None
                    else None
                )
                if result is None:
                    result = view(
                        None,
                        embeds=embeds,
                        past_key_values=cache,
                        attention_mask=mask,
                        position_ids=positions,
                        intermediate_output=local_output,
                        final_layer_norm_intermediate=False,
                    )
                    self.replay_stats["eager"] += 1
            embeds = result[0]
            if result[1] is not None:
                hidden = result[1]
                if intermediate_output == "all":
                    # Each local loop includes its end; the next loop owns that
                    # boundary, and the global final output is normalized below.
                    hidden = hidden[:, :-1]
                hidden = self._move(hidden, span.device, self.head_device, "intermediate")
                if isinstance(intermediate_output, list) or intermediate_output == "all":
                    collected.append(hidden)
                else:
                    intermediate = hidden
            if caches is not None:
                next_caches.extend(result[2])
            source = span.device
        embeds = self._move(embeds, source, self.head_device, "hidden")
        with (
            torch.cuda.device(self.head_device)
            if self.head_device.type == "cuda"
            else contextlib.nullcontext()
        ):
            norm = self.groups[self.devices.index(self.head_device)].norm
            embeds = norm(embeds)
            if intermediate_output == "all":
                collected.append(embeds.unsqueeze(1).clone())
            if collected:
                intermediate = torch.cat(collected, dim=1)
            if intermediate is not None and final_layer_norm_intermediate:
                intermediate = norm(intermediate)
        return (embeds, intermediate, next_caches) if caches is not None else (embeds, intermediate)


@contextlib.contextmanager
def place_qwen_ranges(model, devices, capacity, *, source_patcher=None, **kwargs):
    """An exclusive execution scope returning (ordinary Qwen wrapper, placement).

    Supply an unpatched CPU model or pass its source_patcher to unload all
    clones under the source claim. Dynamic ranges own private slots over the
    same backing.
    KV belongs to each generation, never this adapter.
    The original wrapper, block list and state-dict keys remain unchanged.
    A supplied source_patcher is unloaded under the same exclusive source claim
    before placement, so an ordinary loaded CLIP needs no separate source claim.

    Pass `model_state` to generate a single-sequence CPU ModelState snapshot.
    Generation replaces its values only on success; copy an input snapshot to
    branch from it. Before continuing, prepend metadata.pending to new tokens
    and offset any explicit positions by metadata.position. With no explicit
    positions, KV length supplies them. Capacity must cover metadata.length,
    all embedded rows (including pending), and the requested output count.
    Snapshots use ordinary ModelState readback, save_async and open APIs.

    `workspace` is a per-device byte allowance for prefill/decode activations,
    projection, transfers and (when enabled) graph-private memory. Its default
    and floor are the loader's generic minimum, not a measured replay budget.
    Callers must size it for their workload; no graph fit is promised. `room`
    caps weights plus KV/counters after workspace, never unreserved capacity.
    Reservations join an outer job and last until that job ends, including
    after a failed generation; this scope always tears down its own resources.
    """
    if type(model) not in (llama.Qwen3_06B, llama.Qwen3_4B, llama.Qwen3_8B):
        raise PlacementRefused(
            "range execution supports dense text Qwen3 wrappers only"
        )
    if source_patcher is not None and not any(module is model for module in source_patcher.model.modules()):
        raise PlacementRefused("source patcher does not own the Qwen model")
    with memory_reservations.job() as job, contextlib.ExitStack() as ownership:
        # Shard wrappers are new objects, but their backing is the source's.
        # Protect those identities before even preparing a second placement.
        sources = list(model.model.modules())
        with memory_reservations.LOCK:
            if any(source in job.alone for source in sources):
                raise memory_reservations.AdmissionRefused(
                    "Qwen source already has an active placement in this job",
                    memory_reservations.MODEL_IN_USE,
                    None,
                    0,
                    0,
                    True,
                )
            owners = [] if source_patcher is None else [source_patcher]
            ownership.enter_context(
                memory_reservations.exclusive(owners, places=sources)
            )
        if source_patcher is not None:
            validate_qwen_source(model, source_patcher)
            model_management.unload_model_and_clones(source_patcher, all_devices=True)
        placement = QwenRanges(
            model, devices, capacity, source_patcher=source_patcher, **kwargs
        )
        ownership.enter_context(memory_reservations.executing(placement.patchers))
        working = {}
        for device, amount in zip(placement.devices, placement.working_bytes):
            if amount:
                device = torch.device("cpu") if device.type == "cpu" else device
                working[device] = working.get(device, 0) + amount
        job.place(
            working=working,
            weights={patcher: patcher.model_size() for patcher in placement.patchers},
        )
        placed = copy.copy(model)
        placed._modules = dict(model._modules)
        placed.model = placement

        def generate_state(*args, **kwargs):
            if not placement.active:
                raise PlacementRefused("Qwen ranges are outside their execution scope")
            arguments = (
                inspect.signature(model.generate).bind(*args, **kwargs).arguments
            )
            # Dense blocks reuse their hidden input as an output buffer. The
            # initial embeddings belong to the caller, including on failure.
            if arguments.get("embeds") is not None:
                arguments["embeds"] = arguments["embeds"].clone()
            state = arguments.get("model_state")
            if state is None:
                return type(model).generate(placed, **arguments)
            if arguments.get("max_length", 256) <= 0:
                return []
            embeds = arguments.get("embeds")
            if embeds is not None and embeds.ndim == 3 and embeds.shape[0] != 1:
                raise ValueError("Qwen generation snapshots support one sequence")
            # Commit only a complete generation. Failed forwards, callbacks or
            # readbacks leave the caller's snapshot and saved versions intact.
            if state.patcher is not None:
                raise ValueError("Qwen ranges need a CPU-backed range snapshot")
            working = state.copy()
            if "penalty_tokens" not in working.metadata:
                working.metadata["penalty_tokens"] = list(
                    arguments.get("initial_tokens", [])
                )
            # Snapshot readback is working host memory until the output cache
            # owns it through ModelState._comfy_cache_tensors.
            cpu = torch.device("cpu")
            host_working = sum(
                amount
                for device, amount in zip(placement.devices, placement.working_bytes)
                if device.type == "cpu"
            )
            job.place(
                working={
                    cpu: host_working
                    + placement.kv_layer_bytes * placement.config.num_hidden_layers
                }
            )
            arguments["model_state"] = working
            result = _RangeGenerate(placed, working).generate(**arguments)
            state._values = working._values
            return result

        placed.generate = generate_state
        if placement.replay_enabled:
            original_generate = placed.generate

            @functools.wraps(original_generate)
            def generate(*args, **kwargs):
                session = _StepReplay(placement)
                token = placement._request.set(session)
                try:
                    return original_generate(*args, **kwargs)
                finally:
                    placement._request.reset(token)
                    session.close()

            placed.generate = generate
        # Attempt every detach even if loading, graph teardown or a detach fails.
        with contextlib.ExitStack() as cleanup:

            def detach(patcher):
                if patcher.is_dynamic():
                    # The outer job may continue. Finish this range's reads
                    # before releasing its private address space and host pins.
                    devices = [patcher.load_device]
                    streams = memory_reservations.thread_streams(devices)
                    streams.update(memory_reservations.shared_streams(devices))
                    for stream in streams.values():
                        stream.synchronize()
                if patcher in model_management.loaded_models():
                    model_management.unload_model_and_clones(
                        patcher, unload_additional_models=False, all_devices=True
                    )
                else:
                    # A load may fail before registering its partial placement.
                    patcher.detach()
                if patcher.is_dynamic():
                    vbar = patcher.model.dynamic_vbars.pop(patcher.load_device, None)
                    if vbar is not None:
                        vbar.close()
                # Fresh wrappers of these same source layers may be admitted
                # again in an outer job. Detached weights are no longer held
                # as a pending load of the old wrapper.
                job.place(weights={patcher: 0})

            for patcher in placement.patchers:
                cleanup.callback(detach, patcher)
            try:
                model_management.load_models_gpu(
                    placement.patchers,
                    force_full_load=not any(p.is_dynamic() for p in placement.patchers),
                )
                for patcher in placement.patchers:
                    group, device = patcher.model, patcher.load_device
                    vbar = (
                        group.dynamic_vbars.get(device)
                        if patcher.is_dynamic()
                        else None
                    )
                    for module in group.modules():
                        slot = getattr(module, "_v", None)
                        if slot is not None:
                            if vbar is None or slot[0] is not vbar:
                                raise PlacementRefused(
                                    "Qwen slot belongs to another range"
                                )
                        elif any(
                            p.device != device for p in module.parameters(recurse=False)
                        ):
                            raise PlacementRefused(
                                "ModelPatcher did not load a fully resident Qwen range"
                            )
                placement.active = True
                yield placed, placement
            finally:
                placement.active = False
                session = placement._request.get()
                if session is not None:
                    session.close()
