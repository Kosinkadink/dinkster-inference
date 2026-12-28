"""Bounded expert banks using the ordinary dynamic weight and packed cast paths."""

import contextlib
import json
import math
import threading
import weakref

import torch

from dinkster_inference import memory_management as memory, memory_reservations
from dinkster_inference import model_management, ops


class ExpertTiles(torch.nn.Module):
    """A bank partitioned before loading, with one patcher unit per tile.

    Checkpoints supply ``tiles.<index>.weight`` and the usual MoEExperts bias
    and quantization metadata. Scales belong to that tile, not to a separate
    resident bank. The final tile can contain fewer experts. A loader maps
    source ranges to these keys without concatenating or expanding the bank.

    Include the children, not this bank's parent block, in dynamic VRAM and
    prefetch units. A call holds at most its selected tile. The shared caster
    owns allocation, packed staging, stream ordering and cancellation cleanup.
    """

    def __init__(self, num_experts, in_features, out_features, *, tile_size, operations,
                 bias=False, device=None, dtype=None):
        super().__init__()
        for name, value in (("num_experts", num_experts), ("tile_size", tile_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.num_experts = num_experts
        self.tile_size = tile_size
        self.tiles = torch.nn.ModuleList([
            operations.MoEExperts(min(tile_size, num_experts - first), in_features,
                                  out_features, bias=bias, device=device, dtype=dtype)
            for first in range(0, num_experts, tile_size)
        ])

    @contextlib.contextmanager
    def tile_resident(self, input, tile_index):
        """Yield ``linear(values, local_expert_id)`` for one tile's lifetime.

        The cast stays packed even when full-precision matrix math is selected.
        Existing MoEExperts math expands only the selected expert, including
        its row or block scales. No call to bank_resident expands a whole bank.
        The callable expires on exit so a retained callable cannot read reused
        stream scratch. No cast tensor is stored on the model.
        """
        if isinstance(tile_index, bool) or not isinstance(tile_index, int) or not 0 <= tile_index < len(self.tiles):
            raise IndexError("expert tile index out of range")
        tile = self.tiles[tile_index]
        ops.run_every_op()
        with tile._cast_bank(input) as values:
            active = values

            def linear(values, local_expert_id):
                if active is None:
                    raise RuntimeError("expert tile callable used outside its context")
                if (isinstance(local_expert_id, bool) or not isinstance(local_expert_id, int)
                        or not 0 <= local_expert_id < tile.num_experts):
                    raise IndexError("local expert index out of range")
                ops.run_every_op()
                return tile._expert_linear_impl(values, *active, local_expert_id)

            try:
                yield linear
            finally:
                active = None

    def expert_linear(self, input, expert_id):
        """Demand-cast one expert's tile; grouped dispatch uses tile_resident."""
        if isinstance(expert_id, bool) or not isinstance(expert_id, int) or not 0 <= expert_id < self.num_experts:
            raise IndexError("expert index out of range")
        tile_index, local_expert_id = divmod(expert_id, self.tile_size)
        with self.tile_resident(input, tile_index) as linear:
            return linear(input, local_expert_id)


class PackedExpertSource:
    """Bind a validated row-major checkpoint to scoped shared expert operations.

    ``banks`` maps absolute layers to (gate_up_key, down_key). Tile roots live
    only in acquire, outside the dense model tree. CPU reads use the reader's
    bounded part iterator. Codes and scales stay packed on transfer; only the
    selected expert can expand inside MoEExperts. There is no tensor-pair path.

    Private packed buffers use shared admission. Kernel fallback working space
    is reserved separately, including source clones and scale repacking on CPU.
    The conservative per-expert bound is independent of total bank size. The
    caller supplies immutable validated files and uses the acquiring stream,
    joining any other reader stream before leaving the context.
    """

    def __init__(self, checkpoint, banks):
        self.checkpoint = checkpoint
        self.banks = dict(banks)
        self._lease = threading.Lock()
        self._working = weakref.WeakKeyDictionary()
        for keys in self.banks.values():
            if len(keys) != 2:
                raise ValueError("Expected gate/up and down bank keys")
            for key in keys:
                tensor = checkpoint.manifest["tensors"][key]
                if (tensor["encoding"] not in ("int8-row", "nvfp4")
                        or len(tensor["shape"]) != 3 or tensor["shape"][2] % 16):
                    raise ValueError("Expected quantized row-major expert banks with width divisible by 16")

    def _reserve(self, job, device, size):
        reserved = self._working.setdefault(job, {})
        before = reserved.get(device, 0)
        if size > before:
            job.place(working={device: job.working.get(device, 0) + size - before})
            reserved[device] = size

    @contextlib.contextmanager
    def acquire(self, layer, start, stop, *, device, dtype):
        """Yield paired projections taking (values, true tile-local expert ID)."""
        if (type(start) is not int or type(stop) is not int or not 0 <= start < stop
                or start % 16 or stop - start > 16):
            raise ValueError("Expected an aligned expert tile of at most 16 experts")
        keys = self.banks[layer]
        tensors = [self.checkpoint.manifest["tensors"][key] for key in keys]
        if any(stop > tensor["shape"][0] for tensor in tensors):
            raise IndexError("Expert range outside bank")
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Expected floating expert compute dtype")
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if device.type not in ("cpu", "cuda"):
            raise ValueError("Packed expert leases currently support CPU and CUDA")
        if not self._lease.acquire(blocking=False):
            raise RuntimeError("An expert lease is already live")
        owner = {}
        active = True
        executing = threading.Lock()
        try:
            with memory_reservations.job() as job, contextlib.ExitStack() as scopes:
                def allocate(shape, kind):
                    size = math.prod(shape) * kind.itemsize
                    return model_management.allocate_private_cast(size, "cpu", owner).view(kind).view(shape)

                count = stop - start
                largest = max(math.prod(tensor["shape"][1:]) for tensor in tensors)
                # Covers bounded reader clones, nibble conversion and scale padding.
                self._reserve(job, torch.device("cpu"), count * largest * 4 + (1 << 20))
                projections = []
                # FP32 scale math is rounded to the input dtype by shared MoEExperts.
                operations = ops.mixed_precision_ops(compute_dtype=torch.float32)
                for key, tensor in zip(keys, tensors):
                    ops.run_every_op()
                    rows, width = tensor["shape"][1:]
                    nvfp4 = tensor["encoding"] == "nvfp4"
                    padded_rows = (rows + 15) // 16 * 16 if nvfp4 else rows
                    codes = allocate((count, padded_rows, width // 2 if nvfp4 else width), torch.uint8 if nvfp4 else torch.int8)
                    if nvfp4:
                        codes.zero_()
                        scale_rows, scale_cols = (rows + 127) // 128 * 128, (width // 16 + 3) // 4 * 4
                        scales = allocate((count, scale_rows, scale_cols), torch.float8_e4m3fn)
                        scales.zero_()
                        outer = allocate((count,), torch.float32)
                    else:
                        scales = allocate((count, rows, 1), torch.float32)
                    for lo, hi, parts in self.checkpoint.iter_expert_parts(key, start, stop):
                        ops.run_every_op()
                        if nvfp4:
                            from comfy_kitchen.float_utils import swap_nibbles, to_blocked

                            for local in range(hi - lo):
                                index = lo - start + local
                                codes[index, :rows].copy_(swap_nibbles(parts["weight"][local]))
                                scales[index].copy_(to_blocked(parts["weight_scale"][local], flatten=False))
                                outer[index].copy_(parts["weight_scale_2"][local].reshape(()))
                        else:
                            codes[lo - start:hi - start].copy_(parts["weight"])
                            scales[lo - start:hi - start].copy_(parts["weight_scale"])
                        del parts
                    root = ExpertTiles(count, width, rows, tile_size=count, operations=operations, bias=False, device="cpu")
                    state = {"tiles.0.weight": codes, "tiles.0.weight_scale": scales,
                             "tiles.0.comfy_quant": torch.tensor(list(json.dumps({"format": "nvfp4" if nvfp4 else "int8_tensorwise"}).encode()), dtype=torch.uint8)}
                    if nvfp4:
                        state["tiles.0.weight_scale_2"] = outer
                    root.load_state_dict(state)
                    tile = root.tiles[0]
                    if device.type != "cpu":
                        # Reuse the shared packed gather, including all scale levels.
                        size = memory.vram_aligned_size([tile.weight, tile.bias])
                        buffer = model_management.allocate_private_cast(size, device, owner)
                        model_management.cast_to_gathered([tile.weight, tile.bias], buffer)
                        tile.weight = torch.nn.Parameter(memory.interpret_gathered_like([tile.weight], buffer)[0], requires_grad=False)
                    template = torch.empty((0, width), device=device, dtype=dtype)
                    project = scopes.enter_context(root.tile_resident(template, 0))

                    def projection(input, local_expert_id, *, project=project, rows=rows, width=width):
                        if not active:
                            raise RuntimeError("Expert projection used outside its context")
                        if input.device != device or input.dtype != dtype or input.ndim != 2 or input.shape[1] != width:
                            raise ValueError("Expert projection input must match the lease device, dtype and width")
                        # Bound eager dequantization scratch, casts and projection output.
                        # Only one selected expert expands, never all count experts.
                        if not executing.acquire(blocking=False):
                            raise RuntimeError("Expert projections cannot execute concurrently")
                        try:
                            self._reserve(job, device, largest * 64 + input.numel() * 8 + input.shape[0] * rows * 8)
                            return project(input, local_expert_id)
                        finally:
                            executing.release()

                    projections.append(projection)
                try:
                    yield tuple(projections)
                finally:
                    # Fence consumers before any packed storage can retire.
                    model_management.retire_private_casts(owner.get("private_allocations", ()))
                    owner.clear()
        finally:
            active = False
            try:
                model_management.retire_private_casts(owner.get("private_allocations", ()))
            finally:
                self._lease.release()
