"""Resident dense Qwen ranges using the shared planner and existing forward.

This is an execution-scoped adapter, not a Qwen allocator or a streaming path.
Room includes weights and live KV, after the caller's working-memory reserve.
CPU indices are logical ranks for CPU contract checks, not separate devices.
"""

import contextlib
import copy

import torch

from dinkster_inference import model_management, model_patcher
from dinkster_inference.block_placement import PlacementRefused, plan_spans
from dinkster_inference.text_encoders import llama


class QwenRanges(torch.nn.Module):
    """Orchestrates shallow views; each view runs Llama2_.forward unchanged."""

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
    ):
        super().__init__()
        if type(model) not in (llama.Qwen3_06B, llama.Qwen3_4B, llama.Qwen3_8B):
            raise PlacementRefused(
                "range execution supports dense text Qwen3 wrappers only"
            )
        core = model.model
        if not hasattr(core, "lm_head") or core.norm is None:
            raise PlacementRefused(
                "range execution requires an untied head and final norm"
            )
        if core.graph_dynamic_vbar_blocks:
            raise PlacementRefused(
                "range execution does not accept an already graphed model"
            )
        if any(value.device.type != "cpu" for value in model.parameters()):
            raise PlacementRefused(
                "supply an unloaded CPU model; ModelPatcher loads each range"
            )
        if any(getattr(module, "_v", None) is not None for module in model.modules()):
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
            torch.device(head_device) if head_device is not None else self.devices[-1]
        )
        if (
            self.embedding_device not in self.devices
            or self.head_device not in self.devices
        ):
            raise PlacementRefused(
                "embedding and head owners must be participating devices"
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
        self.config = copy.copy(core.config)
        self.graph_dynamic_vbar_blocks = False
        self.layer_bytes = [
            model_management.module_size(layer) for layer in core.layers
        ]
        self.kv_layer_bytes = (
            2
            * batch
            * capacity
            * core.config.num_key_value_heads
            * core.config.head_dim
            * self.dtype.itemsize
        )
        outside = [0] * len(self.devices)
        outside[self.devices.index(self.embedding_device)] += (
            model_management.module_size(core.embed_tokens)
        )
        outside[self.devices.index(self.head_device)] += model_management.module_size(
            core.norm
        ) + model_management.module_size(core.lm_head)
        # Reserve the small shared fixed-KV counters even when the CPU fallback uses tuples.
        if core.fixed_kv:
            outside = [value + batch * 12 for value in outside]
        if room is None:
            reserve = model_management.minimum_inference_memory()
            room = [
                max(0, int(model_management.get_free_memory(device) - reserve))
                for device in self.devices
            ]
        if len(room) != len(self.devices) or any(
            type(value) is not int or value < 0 for value in room
        ):
            raise PlacementRefused("room needs one nonnegative byte count per device")
        self.room, self.outside_bytes = list(room), outside
        if any(free < extra for free, extra in zip(room, outside)):
            raise PlacementRefused(
                "embedding, head or KV counters exceed their owner's room"
            )
        available = [free - extra for free, extra in zip(room, outside)]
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
        self.groups = torch.nn.ModuleList(torch.nn.Module() for _ in self.devices)
        self.ranges = []
        for span in self.spans:
            view = copy.copy(core)
            view._modules = dict(core._modules)
            view.config = copy.copy(core.config)
            view.config.num_hidden_layers = span.last - span.first
            view.layers = torch.nn.ModuleList(core.layers[span.first : span.last])
            view.norm = None
            del view._modules["embed_tokens"]
            del view._modules["lm_head"]
            self.groups[self.devices.index(span.device)].body = view
            self.ranges.append((span, view))
        self.groups[
            self.devices.index(self.embedding_device)
        ].embed_tokens = core.embed_tokens
        self.groups[self.devices.index(self.head_device)].norm = core.norm
        self.groups[self.devices.index(self.head_device)].lm_head = core.lm_head
        self.patchers = [
            model_patcher.ModelPatcher(
                group,
                torch.device("cpu") if device.type == "cpu" else device,
                torch.device("cpu"),
            )
            for device, group in zip(self.devices, self.groups)
            if len(group._modules)
        ]
        self.transfers = {}
        self.range_calls = [0] * len(self.spans)
        self.active = False

    @property
    def embed_tokens(self):
        return self.groups[self.devices.index(self.embedding_device)].embed_tokens

    @property
    def lm_head(self):
        return self.groups[self.devices.index(self.head_device)].lm_head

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
            "transfers": [
                {"source": source, "target": target, "kind": kind, "bytes": value}
                for (source, target, kind), value in self.transfers.items()
            ],
        }

    def _move(self, tensor, source, target, kind):
        if tensor is None or source == target:
            return tensor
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
        *,
        embeds=None,
        past_key_values=None,
        attention_mask=None,
        position_ids=None,
        input_ids=None,
        embeds_info=None,
        **kwargs,
    ):
        if not self.active:
            raise PlacementRefused("Qwen ranges are outside their execution scope")
        if kwargs or embeds_info:
            raise PlacementRefused(
                "range execution supports dense generation without intermediate or multimodal options"
            )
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
        next_caches = []
        for rank, (span, view) in enumerate(self.ranges):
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
            with (
                torch.cuda.device(span.device)
                if span.device.type == "cuda"
                else contextlib.nullcontext()
            ):
                result = view(
                    None,
                    embeds=embeds,
                    past_key_values=cache,
                    attention_mask=mask,
                    position_ids=positions,
                )
            embeds = result[0]
            if caches is not None:
                next_caches.extend(result[2])
            source = span.device
            self.range_calls[rank] += 1
        embeds = self._move(embeds, source, self.head_device, "hidden")
        with (
            torch.cuda.device(self.head_device)
            if self.head_device.type == "cuda"
            else contextlib.nullcontext()
        ):
            embeds = self.groups[self.devices.index(self.head_device)].norm(embeds)
        return (embeds, None, next_caches) if caches is not None else (embeds, None)


@contextlib.contextmanager
def place_qwen_ranges(model, devices, capacity, **kwargs):
    """An exclusive execution scope returning (ordinary Qwen wrapper, placement).

    Supply an unpatched CPU model. ModelPatcher owns all weight movement and
    unloads to CPU on exit. KV belongs to each generation, never this adapter.
    The original wrapper, block list and state-dict keys remain unchanged.
    """
    placement = QwenRanges(model, devices, capacity, **kwargs)
    placed = copy.copy(model)
    placed._modules = dict(model._modules)
    placed.model = placement
    try:
        model_management.load_models_gpu(placement.patchers, force_full_load=True)
        for device, group in zip(placement.devices, placement.groups):
            expected = torch.device("cpu") if device.type == "cpu" else device
            if any(parameter.device != expected for parameter in group.parameters()):
                raise PlacementRefused(
                    "ModelPatcher did not load a fully resident Qwen range"
                )
        placement.active = True
        yield placed, placement
    finally:
        placement.active = False
        for patcher in placement.patchers:
            patcher.detach()
