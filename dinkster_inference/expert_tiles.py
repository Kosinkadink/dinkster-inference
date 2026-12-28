"""Bounded expert banks using the ordinary dynamic weight and packed cast paths."""

import contextlib

import torch

from dinkster_inference import ops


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


class ExpertTileSource:
    """Lease paired projections from caller-owned, already-loaded tile banks.

    ``layers`` maps absolute layer IDs to (gate_up, down) ExpertTiles. The
    loader owns and registers those roots as independent dynamic units. This
    binding neither loads weights nor changes their placement or ownership.
    """

    def __init__(self, layers):
        self.layers = dict(layers)
        for gate_up, down in self.layers.values():
            if gate_up.num_experts != down.num_experts or gate_up.tile_size != down.tile_size:
                raise ValueError("paired expert banks must have matching tile boundaries")

    @contextlib.contextmanager
    def acquire(self, layer, start, stop, *, device, dtype):
        gate_up, down = self.layers[layer]
        if (isinstance(start, bool) or not isinstance(start, int)
                or isinstance(stop, bool) or not isinstance(stop, int)
                or start < 0 or start >= gate_up.num_experts
                or start % gate_up.tile_size
                or stop != min(start + gate_up.tile_size, gate_up.num_experts)):
            raise IndexError("expert lease must cover exactly one aligned tile")
        # Only dtype and device are needed by the ordinary scoped caster.
        anchor = torch.empty(0, device=device, dtype=dtype)
        index = start // gate_up.tile_size
        with gate_up.tile_resident(anchor, index) as project:
            with down.tile_resident(anchor, index) as reduce:
                yield project, reduce
