"""Contiguous ranges of a model's blocks on several devices.

Experimental. `place_blocks(model, ...)` takes a dynamic model patcher that already holds
a copy of the model on every other device (`multigpu.create_multigpu_deepclones`) and
returns one whose forward runs each block on the device that keeps it:

- `plan_spans` cuts the blocks, in the order the model runs them, into one range per
  device: by forced block counts, by shares of the weights, or by the room each device
  has. It reports the ranges and bytes it uses and refuses what it cannot honor. A cut
  by room is made when sampling is prepared, from what each device has free then and
  the working memory the model asks for the latent at hand, and a later sampling keeps
  it unless another cut leaves the devices less short of room. Free is what
  `memory_reservations.unreserved` gives, so memory other jobs reserved is not planned
  into, and inside a memory job the placement states its share of every device at once:
  working memory, and the bytes of its range a device can keep;
- on every device's patcher the blocks another device keeps are replaced by `PlacedBlock`
  through object patches, so a device loads, stages and keeps only its own range. The
  model's own block loop runs unchanged on the first device. A `PlacedBlock` passes the
  call it receives to the same block of the copy that keeps it, on that device's thread
  of the sampler's `MultiGPUThreadPool`; the block's inputs cross to that device once and
  stay there while consecutive blocks run, and the result is written back into the
  tensors the loop handed over when the loop's own device needs it again;
- conditions run one after another over all devices: a `CALC_COND_BATCH` wrapper takes
  the copies away from the CFG pool's scheduler for the call, so no device runs a whole
  forward of its own.

Staging is `model_prefetch` on each device, over that device's range only. Nothing here
allocates or evicts device memory: a device that cannot keep its whole range is sent the
rest of it for every forward by its own patcher, and `BlockPlacement.describe` says how
many bytes of each range a device keeps and how many it is sent. Nothing falls back: a
model or forward that cannot be placed raises `PlacementRefused` with the reason.
"""

from __future__ import annotations

import weakref
from typing import NamedTuple

import torch

import dinkster_inference.memory_reservations
import dinkster_inference.model_management
import dinkster_inference.model_prefetch
import dinkster_inference.ops
import dinkster_inference.patcher_extension

RUN = "block_placement"
# The placement whose cut each model was last prepared with, by the first device's model.
_PREPARED = weakref.WeakKeyDictionary()


class PlacementRefused(RuntimeError):
    """The blocks cannot be placed, or the forward cannot run placed; nothing ran in its place."""


class Span(NamedTuple):
    """Blocks `first` up to `last`, exclusive, in the order the model runs them."""

    device: torch.device
    first: int
    last: int
    bytes: int


def _cut(sizes, devices, bounds):
    return [Span(device, first, last, sum(sizes[first:last]))
            for device, first, last in zip(devices, bounds, bounds[1:]) if last > first]


def plan_spans(sizes, devices, counts=None, shares=None, room=None):
    """One contiguous range of blocks per device, in device order.

    `sizes` are the blocks' weight bytes. Exactly one of these decides the cut:

    - `counts`: blocks per device, used as given;
    - `shares`: relative weight bytes per device; each boundary is the block boundary
      nearest to its share;
    - neither: `room`, the weight bytes each device can keep. The first devices take what
      they have room for. When all devices together are short, every device takes its
      room and an equal part of what is missing, and stages what it cannot keep: the
      working memory a room leaves out is the same guess on every device, so an equal
      part errs alike on all of them.

    With `counts` or `shares`, a `room` is a limit: a range that exceeds its device's room
    is refused with the shortfall. A device left without blocks has no span.
    """
    count, total = len(sizes), sum(sizes)
    limit = room if counts is not None or shares is not None else None
    if counts is not None and shares is not None:
        raise PlacementRefused("give block counts or shares, not both")
    for name, given in (("counts", counts), ("shares", shares), ("room", room)):
        if given is not None and len(given) != len(devices):
            raise PlacementRefused(f"{len(devices)} devices need {len(devices)} {name}, not {len(given)}")
    if counts is not None:
        if any(c < 0 for c in counts) or sum(counts) != count:
            raise PlacementRefused(f"block counts {tuple(counts)} do not add up to the model's {count} blocks")
        bounds = [sum(counts[:i]) for i in range(len(devices) + 1)]
    else:
        if shares is None:
            if room is None:
                raise PlacementRefused("placing blocks needs counts, shares or each device's room")
            if total <= sum(room):
                bounds, first = [0], 0
                for free in room:
                    while first < count and sum(sizes[bounds[-1]:first + 1]) <= free:
                        first += 1
                    bounds.append(first)
                if first < count:
                    # Whole blocks do not pack into the rooms although their bytes would.
                    shares = room
            else:
                shares = [free + (total - sum(room)) / len(room) for free in room]
        if shares is not None:
            if any(s < 0 for s in shares) or sum(shares) <= 0:
                raise PlacementRefused(f"shares {tuple(shares)} leave no device a part of the weights")
            # Weight bytes before each block boundary, and the boundary nearest each target.
            before = [sum(sizes[:i]) for i in range(count + 1)]
            bounds = [0]
            for i in range(1, len(devices)):
                target = total * sum(shares[:i]) / sum(shares)
                nearest = min(range(bounds[-1], count + 1), key=lambda b: (abs(before[b] - target), b))
                bounds.append(nearest)
            bounds.append(count)
    spans = _cut(sizes, devices, bounds)
    if limit is not None:
        by_device = dict(zip(devices, limit))
        short = [(span, span.bytes - by_device[span.device]) for span in spans if span.bytes > by_device[span.device]]
        if short:
            raise PlacementRefused("; ".join(
                f"blocks {span.first} to {span.last - 1} need {span.bytes} bytes on {span.device}, {over} more than its room"
                for span, over in short))
    return spans


class _Family(NamedTuple):
    """What the placement must know of a model class: the attributes that hold its blocks,
    in the order its loop runs them, and how that loop stages a block before it runs
    (`model_prefetch.prefetch_queue_pop` keywords, or None when its loop stages nothing)."""

    lists: tuple
    stage: dict | None


def _family(diffusion_model):
    import dinkster_inference.ldm.flux.model
    import dinkster_inference.ldm.minimax.model

    if isinstance(diffusion_model, dinkster_inference.ldm.minimax.model.MiniMaxH3Model):
        return _Family(("blocks",), {"malloc_scope": "block"})
    if isinstance(diffusion_model, dinkster_inference.ldm.flux.model.Flux):
        return _Family(("double_blocks", "single_blocks"), None)
    return None


def _map(value, change):
    """`value` with `change` applied to every tensor in its tuples, lists and dicts."""
    if isinstance(value, torch.Tensor):
        return change(value)
    if isinstance(value, tuple):
        items = [_map(item, change) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [_map(item, change) for item in value]
    if isinstance(value, dict):
        return {key: _map(item, change) for key, item in value.items()}
    return value


def _nbytes(tensor):
    if tensor is None:
        return 0
    tensor = getattr(tensor, "_qdata", tensor)
    return tensor.numel() * tensor.element_size()


def _streamed(module):
    """Weight bytes in `module` whose place lies above the watermark of their device's VBAR."""
    return sum(
        _nbytes(getattr(layer, "weight", None)) + _nbytes(getattr(layer, "bias", None))
        for layer in module.modules()
        if getattr(layer, "_v", None) is not None and dinkster_inference.ops.vbar_above_watermark(layer))


def _inputs(args, kwargs):
    """The call's arguments without `transformer_options`, whose values stay where they are."""
    return args, {key: value for key, value in kwargs.items() if key != "transformer_options"}


class PlacedBlock(torch.nn.Module):
    """Stands in a device's model for a block that another device keeps."""

    def __init__(self, name: str, index: int):
        super().__init__()
        self.name = name
        self.index = index

    def forward(self, *args, **kwargs):
        run = (kwargs.get("transformer_options") or {}).get(RUN)
        if run is None:
            raise PlacementRefused(f"{self.name}[{self.index}] is kept by another device and the forward did not come "
                                   "through the sampler's calc_cond_batch")
        return run.block(self.name, self.index, args, kwargs)


class _Trip:
    """Consecutive blocks away from the device the model's loop runs on."""

    def __init__(self, run, args, kwargs):
        self.run = run
        self.device = None
        self.queue = None
        self.moved = {}
        # The tensors the loop handed over; the result is written back into them.
        self.home = []
        _map(_inputs(args, kwargs), lambda t: self.home.append(t) if t.device == run.home else None)
        # Autograd modes belong to a thread; the other devices' threads take the caller's.
        self.inference = torch.is_inference_mode_enabled()
        self.grad = torch.is_grad_enabled()

    def _to(self, tensor):
        if tensor.device == self.device:
            return tensor
        kept = self.moved.get(id(tensor))
        if kept is None:
            # The source is kept with its copy, so its id cannot name another tensor meanwhile.
            kept = self.moved[id(tensor)] = (tensor, tensor.to(self.device))
            self.run.placement.moved[self.device] += tensor.numel() * tensor.element_size()
        return kept[1]

    def enter(self, device, blocks, options):
        """On `device`'s thread: the stage of `blocks`, the range that runs there now."""
        self.device = device
        stage = self.run.placement.family.stage
        if stage is not None:
            self.queue = dinkster_inference.model_prefetch.make_prefetch_queue(list(blocks), device, options)

    def block(self, block, args, kwargs):
        """On the device's thread: one block. Memory a thread allocates belongs to the
        allocation graph recording on that thread, so the inputs are taken here."""
        stage = self.run.placement.family.stage
        with torch.inference_mode(self.inference), torch.set_grad_enabled(self.grad):
            args, named = _map(_inputs(args, kwargs), self._to)
            if stage is not None:
                dinkster_inference.model_prefetch.prefetch_queue_pop(self.queue, self.device, block, **stage)
            return block(*args, **named, transformer_options=kwargs["transformer_options"])

    def leave(self):
        """On the device's thread: its range has run."""
        stage = self.run.placement.family.stage
        if stage is not None:
            dinkster_inference.model_prefetch.prefetch_queue_pop(self.queue, self.device, None, **stage)
        self.queue = None
        self.moved.clear()

    def back(self, out):
        """`out` on the loop's device, in the tensors the loop handed over where one has
        the shape and type, so the block's scope of the loop's allocation graph ends with
        the memory it began with. Memory of that graph is mapped for its device alone and
        another device cannot write into it: the rows arrive beside it, in memory the
        graph does not record, and are copied in."""
        home = list(self.home)

        def settle(tensor):
            if tensor.device == self.run.home:
                return tensor
            self.run.placement.moved[self.run.home] += tensor.numel() * tensor.element_size()
            with dinkster_inference.model_prefetch.pause_malloc_graph():
                arrived = tensor.to(self.run.home)
            for index, mine in enumerate(home):
                if mine.shape == arrived.shape and mine.dtype == arrived.dtype:
                    del home[index]
                    return mine.copy_(arrived)
            return arrived

        return _map(out, settle)


class _Run:
    """The devices of one `calc_cond_batch` call."""

    def __init__(self, placement, clones, pool):
        self.placement = placement
        self.home = next(iter(clones))
        self.models = {device: patcher.model.diffusion_model for device, patcher in clones.items()}
        self.pool = pool
        self.trip = None

    def _on(self, device, call, *args):
        self.pool.submit(device, call, *args)
        out, error = self.pool.get_result(device)
        if error is not None:
            self.trip = None
            raise error
        return out

    def block(self, name, index, args, kwargs):
        options = kwargs["transformer_options"]
        if options.get("torus") or options.get("seamless_tiling"):
            raise PlacementRefused("seamless tiling is not run over placed blocks")
        placement = self.placement
        device = placement.keeper(name, index)
        blocks = getattr(self.models[device], name)
        trip = self.trip
        if trip is None:
            trip = self.trip = _Trip(self, args, kwargs)
        if trip.device != device:
            if trip.device is not None:
                self._on(trip.device, trip.leave)
            last = index
            while last < len(blocks) and placement.keeper(name, last) == device:
                last += 1
            self._on(device, trip.enter, device, blocks[index:last], options)
        out = self._on(device, trip.block, blocks[index], args, kwargs)
        placement.ran[device] += 1
        # The loop's device takes the rows back when it runs the next block, or the list ends.
        if index + 1 == len(blocks) or placement.keeper(name, index + 1) == self.home:
            self._on(device, trip.leave)
            self.trip = None
            out = trip.back(out)
        return out


class _Count(dict):
    def __missing__(self, key):
        return 0


class BlockPlacement:
    """The state `place_blocks` registers on a model patcher."""

    def __init__(self, family, lengths, spans, sizes=None):
        self.family = family
        # (attribute, blocks before it in the model's order, its blocks)
        self.lists = [(name, sum(lengths[:i]), length) for i, (name, length) in enumerate(zip(family.lists, lengths))]
        self.spans = spans
        # The blocks' weight bytes when the cut is made by room, at each sampling.
        self.sizes = sizes
        self.room = None
        # One stand-in for each block, whichever patcher and device it stands in on: clones
        # that run the same cut then carry the same object patches.
        self.standins = {}
        # Per span, the weight bytes its device did not keep in the last forward, and the
        # VBAR watermarks they were read at.
        self.streamed = None
        self._marks = None
        # Weight bytes outside the blocks that the first device did not keep in the last
        # forward. It is sent those of them a forward uses, so at most this many.
        self.streamed_outside_at_most = None
        # device -> blocks it ran in another device's place, and bytes that crossed to it.
        self.ran: dict = _Count()
        self.moved: dict = _Count()

    def keeper(self, name, index):
        position = index + next(start for list_name, start, _ in self.lists if list_name == name)
        return next(span.device for span in self.spans if span.first <= position < span.last)

    def describe(self):
        """The ranges in use: device, first and last block in the model's order, weight bytes.

        Once a forward has run, `resident_bytes` is the part of the range's weights its
        device keeps, and `streamed_bytes` the rest, which the device is sent again in every
        forward that uses them. Both are None before the first forward on a cut."""
        streamed = self.streamed or [None] * len(self.spans)
        return [{"device": str(span.device), "first": span.first, "last": span.last - 1, "bytes": span.bytes,
                 "resident_bytes": None if sent is None else span.bytes - sent, "streamed_bytes": sent}
                for span, sent in zip(self.spans, streamed)]

    def _report(self, run, clones):
        """Records what each device did not keep in the forward that just ran: the weights
        of layers above the watermark of the device's VBAR, which the patcher keeps none of
        and casts for each use. A layer's place in a VBAR does not move, so the figures
        stand while the watermarks do."""
        marks = []
        for device, patcher in clones.items():
            vbar = getattr(patcher.model, "dynamic_vbars", {}).get(device)
            marks.append(None if vbar is None else (weakref.ref(vbar), vbar.get_watermark()))
        if self.streamed is not None and marks == self._marks:
            return
        streamed = []
        for span in self.spans:
            copy = run.models[span.device]
            streamed.append(sum(
                _streamed(getattr(copy, name)[index])
                for name, start, length in self.lists
                for index in range(max(span.first - start, 0), min(span.last - start, length))))
        # The first device's copy has stand-ins for the blocks it does not keep.
        mine = sum(sent for span, sent in zip(self.spans, streamed) if span.device == run.home)
        self.streamed, self._marks = streamed, marks
        self.streamed_outside_at_most = _streamed(run.models[run.home]) - mine

    def _blocks(self, patcher):
        """Each block's name, index and object patch key, and whether `patcher`'s device
        keeps it."""
        for name, _, length in self.lists:
            for index in range(length):
                yield name, index, f"diffusion_model.{name}.{index}", self.keeper(name, index) == patcher.load_device

    def patch(self, patcher):
        """`patcher`'s model keeps its device's blocks; the others are stand-ins."""
        for name, index, key, kept in self._blocks(patcher):
            if kept:
                patcher.object_patches.pop(key, None)
            else:
                patcher.add_object_patch(key, self.standins.setdefault(key, PlacedBlock(name, index)))

    def _as_held(self, patchers):
        """The loaded patcher of each of `patchers`' models, where a sampling of `patchers`
        runs the model exactly as the job that holds it left it: the model was last
        prepared with this placement, each patcher carries the stand-ins of the cut in use,
        and each model is loaded by that patcher or by one with the same weights, object
        patches and kinds of callbacks and wrappers, as a load that joins a model in use
        asks. Raises `PlacementRefused` with what differs, and changes nothing."""
        prepared = _PREPARED.get(patchers[0].model)
        if prepared is None or prepared() is not self:
            raise PlacementRefused("it was last prepared with another placement")
        loaded = []
        for patcher in patchers:
            # A block the device keeps has no patch, and any other the placement's stand-in.
            if any(patcher.object_patches.get(key) is not (None if kept else self.standins.get(key, self))
                   for _, _, key, kept in self._blocks(patcher)):
                raise PlacementRefused(f"this sampling's stand-ins on {patcher.load_device} are another cut's")
            using = next((entry.model for entry in dinkster_inference.model_management.current_loaded_models
                          if entry.model is not None and entry.model.model is patcher.model), None)
            if using is None:
                raise PlacementRefused(f"it is not loaded on {patcher.load_device}")
            if using is not patcher and not (
                    using.callbacks.keys() == patcher.callbacks.keys() and using.wrappers.keys() == patcher.wrappers.keys()
                    and using.clone_has_same_weights(patcher) and using.object_patches == patcher.object_patches):
                raise PlacementRefused(f"it is loaded on {patcher.load_device} with other patches")
            loaded.append(using)
        return loaded

    def match(self, model, clone):
        # A copy is cloned from the first device's patcher and takes its stand-ins with it.
        self.patch(clone)

    def prepare_sampling(self, executor, model, noise_shape, conds, *args, **kwargs):
        self.share(model, noise_shape, conds)
        return executor(model, noise_shape, conds, *args, **kwargs)

    @dinkster_inference.memory_reservations.serialized
    def share(self, model, noise_shape, conds):
        """Before a load: makes the cut where it is by room, checks that every device that
        runs blocks has the working memory of a forward, and states to the calling context's
        memory job, where there is one, what each device is to hold. The job is admitted for
        the cut on all its devices before anything is unloaded or patched, so a refusal
        leaves the cut, the stand-ins, the loaded model and every job's share as they were.

        While another job holds the model, a sampling runs it as that job left it or not at
        all. A job that runs the model has it to itself: a sampling keeps state on the
        model, its current patcher and the staged weights of its layers. A job that holds
        it and does not run it shares it with a sampling that changes nothing: the same
        placement and cut, the stand-ins of that cut, the model loaded on every device with
        the same weights and patches, and working memory for a forward beside what jobs
        reserved. That sampling states its working memory and the weights that are there,
        and nothing of the placement, the patchers or the loaded model is touched: no cut
        is planned, nothing is unloaded and nothing patched. Any other sampling is refused
        with `MODEL_IN_USE` before it states anything, and may run when that job ends.
        Either job may end first: the other keeps the model, which is not unloaded or cut
        again under a job that holds it."""
        import dinkster_inference.sampler_helpers

        reservations = dinkster_inference.memory_reservations
        job = reservations.current()
        try:
            # Also a copy or another model it brings along: the question an unload asks.
            reservations.ensure_unheld([model, *model.get_nested_additional_models()])
            held = None
        except reservations.AdmissionRefused as refused:
            held = refused
        # The working memory of a forward of one condition, which any device needs for the
        # blocks it runs. The sampler batches conditions only into memory left over.
        _, working = dinkster_inference.sampler_helpers.estimate_memory(model, noise_shape, conds)
        working = int(working + dinkster_inference.model_management.minimum_inference_memory())
        patchers = [model] + model.get_additional_models_with_key("multigpu")
        devices = [patcher.load_device for patcher in patchers]
        # Weights outside the blocks stay with the first device.
        outside = [max(0, model.model_size() - sum(span.bytes for span in self.spans))] + [0] * (len(devices) - 1)
        # What a device can hold for this model: what other jobs have not reserved, with
        # the part of the model the job keeps there already, which is not counted as room.
        have = []
        for patcher in patchers:
            kept = job.weights.get(patcher.load_device, {}).get(patcher.model, 0) if job is not None else 0
            have.append(int(reservations.unreserved(patcher.load_device, unloadable=True) + min(kept, patcher.loaded_size())))
        room = [max(0, free - working - beside) for free, beside in zip(have, outside)]
        by_device = dict(zip(devices, room))
        if held is not None:
            try:
                # The question a run asks: another job's run of the model refuses this one.
                with reservations.executing([model]):
                    pass
                loaded = self._as_held(patchers)
                kept = self._ranges(self.spans)
                self._admit(job, patchers, devices, have, working, kept, weights={
                    patcher: min(kept.get(device, 0) + beside, using.loaded_size())
                    for patcher, device, beside, using in zip(patchers, devices, outside, loaded)})
            except (PlacementRefused, reservations.AdmissionRefused) as refused:
                raise reservations.AdmissionRefused(
                    f"{model.model.__class__.__name__} is in use by another job, and this sampling does not run it "
                    f"as that job holds it ({refused}); it may run when that job ends",
                    reservations.MODEL_IN_USE, getattr(refused, "device", held.device),
                    getattr(refused, "requested", held.requested), getattr(refused, "available", held.available),
                    True) from refused
            return
        spans = self.spans
        if self.sizes is not None:
            planned = plan_spans(self.sizes, devices, room=room)

            def short(spans):
                return sum(max(0, span.bytes - by_device.get(span.device, 0)) for span in spans)

            # The cut in use stays while another would leave the devices no less short of room:
            # its blocks are loaded where they are.
            if short(planned) < short(spans):
                spans = planned
        ranges = self._ranges(spans)
        # A device keeps of its range what it has room for and stages the rest, so its
        # weights never ask for more than is there.
        self._admit(job, patchers, devices, have, working, ranges, weights={
            patcher: min(ranges.get(device, 0) + beside, max(0, free - working))
            for patcher, device, free, beside in zip(patchers, devices, have, outside)})
        last = _PREPARED.get(model.model)
        _PREPARED[model.model] = weakref.ref(self)
        if self.sizes is not None:
            self.room = room
        if spans is not self.spans or (last is not None and last() is not self):
            # A device gives up what it loaded for the model before its blocks change, under
            # this placement or from another's cut, since a weight it kept for a block is
            # restored into the model it was taken from.
            dinkster_inference.model_management.unload_model_and_clones(model, all_devices=True)
            self.spans = spans
            self.streamed = self.streamed_outside_at_most = None
        if self.sizes is not None:
            # Also where the cut stays: a clone made before the cut last changed still has
            # the stand-ins of the cut it was made under.
            for patcher in patchers:
                self.patch(patcher)

    @staticmethod
    def _ranges(spans):
        """The weight bytes of `spans` by the device that keeps them."""
        ranges = {}
        for span in spans:
            ranges[span.device] = ranges.get(span.device, 0) + span.bytes
        return ranges

    @staticmethod
    def _admit(job, patchers, devices, have, working, ranges, weights):
        """Checks that the first device and every device that runs blocks has the working
        memory of a forward, and states it whole to `job`, where there is one, with the
        `weights` each patcher keeps: a device without it is refused here, before anything
        runs. A device stages the weights of its range that it does not keep, and needs
        the working memory whatever it keeps."""
        if job is None:
            for at, (device, free) in enumerate(zip(devices, have)):
                if (at == 0 or device in ranges) and free < working:
                    raise PlacementRefused(f"{device} has {free // 2 ** 20} MiB for the {working // 2 ** 20} MiB "
                                           "of working memory a forward needs there")
        else:
            job.place(
                working={device: working for at, device in enumerate(devices) if at == 0 or device in ranges},
                weights=weights,
                # A copy on a device that keeps no block runs nothing there, and the load of
                # the copies takes no working memory on that device.
                idle=[patcher for patcher, device in zip(patchers[1:], devices[1:]) if device not in ranges])

    def calc_cond_batch(self, executor, model, conds, x_in, timestep, model_options):
        clones = model_options.get("multigpu_clones")
        pool = model_options.get("multigpu_thread_pool")
        missing = [str(span.device) for span in self.spans if not clones or span.device not in clones]
        if missing or pool is None:
            raise PlacementRefused(f"the sampler holds no copy of the model on {', '.join(missing) or 'its devices'} "
                                   "(multigpu.create_multigpu_deepclones before place_blocks)")
        if any(cond.get("control") is not None for group in conds if group is not None for cond in group):
            raise PlacementRefused("controls add to the rows between blocks and are not run over placed blocks")
        options = {key: value for key, value in model_options.items() if key != "multigpu_clones"}
        run = _Run(self, clones, pool)
        options["transformer_options"] = {**model_options.get("transformer_options", {}), RUN: run}
        out = executor(model, conds, x_in, timestep, options)
        self._report(run, clones)
        return out


def place_blocks(model, counts=None, shares=None, room=None):
    """A clone of `model` whose blocks are placed over its devices, and the placement.

    `counts`, `shares` and `room` are per device, the patcher's own first and its copies in
    their order, as `plan_spans` takes them. With none of them the cut is made each time
    sampling is prepared, by the room the devices have then; until the first, every block
    stays on the first device.
    """
    if not model.is_dynamic():
        raise PlacementRefused("blocks are placed only under dynamic placement: the older patcher fills a device "
                               "whichever blocks run there")
    copies = model.get_additional_models_with_key("multigpu")
    if not copies:
        raise PlacementRefused("placing blocks needs a copy of the model on a second device "
                               "(multigpu.create_multigpu_deepclones before place_blocks)")
    diffusion_model = model.get_model_object("diffusion_model")
    family = _family(diffusion_model)
    if family is None:
        raise PlacementRefused(f"{type(diffusion_model).__name__} declares no block lists to place")
    lists = [getattr(diffusion_model, name) for name in family.lists]
    if any(isinstance(block, PlacedBlock) for blocks in lists for block in blocks):
        raise PlacementRefused("the model's blocks are placed already")
    devices = [model.load_device] + [copy.load_device for copy in copies]
    sizes = [dinkster_inference.model_management.module_size(block) for blocks in lists for block in blocks]
    lengths = [len(blocks) for blocks in lists]
    if counts is None and shares is None and room is None:
        placement = BlockPlacement(family, lengths, [Span(devices[0], 0, len(sizes), sum(sizes))], sizes)
    else:
        placement = BlockPlacement(family, lengths, plan_spans(sizes, devices, counts, shares, room))
    model = model.clone()
    placement.patch(model)
    model.add_wrapper_with_key(dinkster_inference.patcher_extension.WrappersMP.PREPARE_SAMPLING, RUN, placement.prepare_sampling)
    model.add_callback_with_key(dinkster_inference.patcher_extension.CallbacksMP.ON_MATCH_MULTIGPU_CLONES, RUN, placement.match)
    model.add_wrapper_with_key(dinkster_inference.patcher_extension.WrappersMP.CALC_COND_BATCH, RUN, placement.calc_cond_batch)
    model.match_multigpu_clones()
    return model, placement
