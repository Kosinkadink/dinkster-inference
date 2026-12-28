"""One MiniMax-H3 forward over several GPUs, through the model's own block loop.

Experimental. `split_sequence(model, mode)` takes a model patcher that already holds a
copy of the model on every other device (`multigpu.create_multigpu_deepclones`) and
returns one whose forward cuts the packed rows into one contiguous share per device:

- every block of `MiniMaxH3Model._run_blocks` is replaced through
  `patches_replace["dit"][("double_block", i)]`. The first replacement cuts the rows, the
  rope table and the modulation segments; each runs block `i` of every device's copy on
  that device's share, one thread per device from the sampler's `MultiGPUThreadPool`; the
  last joins the rows on the first device. Between blocks the loop carries the shares as
  one opaque value. Embedding, the token refiner, the time table and the final layer are
  untouched and run on the first device over all rows;
- inside a block, `Attention.forward` runs unchanged on the share, and its attention call
  reaches `sequence_exchange.SequenceExchange` through `optimized_attention_override`.
  The exchange is the only part that knows Ulysses from Ring. A rank runs the
  process-wide attention function, as the exchange's contract says, or under Ulysses
  the whole attention `split_sequence` was given. Ring's part and update kernels are the
  ones `split_sequence` was given, or `dinkster_kitchen`'s for the kernel it was asked
  for by name. Neither reaches the token refiner: its two attention calls stay the
  process-wide attention function, exact unless the process itself selects another;
- conditions run one after another, each over all devices: a `CALC_COND_BATCH` wrapper
  takes the copies away from the CFG pool's scheduler for the call.

Nothing falls back: a forward that cannot be split raises `SplitRefused` with the reason.
"""

from __future__ import annotations

import functools
import threading

import torch

import dinkster_inference.model_prefetch
import dinkster_inference.patcher_extension
from dinkster_inference.ldm.modules.sequence_exchange import SequenceExchange, SequenceExchangeEnded, _shares

RUN = "minimax_h3_sequence_split"


class SplitRefused(RuntimeError):
    """The forward cannot run split; nothing ran in its place."""


def _cut_segments(segments, start, stop, device):
    cut = []
    for a, b, row in segments:
        low, high = max(a, start), min(b, stop)
        if low >= high:
            continue
        if isinstance(row, torch.Tensor):
            row = row[low - a:high - a].to(device)
        cut.append((low - start, high - start, row))
    return cut


class _Run:
    """The devices of one `calc_cond_batch` call."""

    def __init__(self, split, clones, pool):
        self.split = split
        self.devices = list(clones)
        self.models = [patcher.model.diffusion_model for patcher in clones.values()]
        self.pool = pool


class _Forward:
    """The shares of one forward, carried from block to block."""

    def __init__(self, run: _Run, rows: torch.Tensor, args: dict):
        self.run = run
        devices = run.devices
        self.bounds = _shares(rows.shape[0], len(devices))
        self.rows = rows
        self.whole = (rows, args["t_emb"], args["rope_freqs"], args["mod_segments"], args["transformer_options"])
        self.shares = [None] * len(devices)
        self.t_emb = [None] * len(devices)
        self.rope = [None] * len(devices)
        self.segments = [None] * len(devices)
        self.queues = [None] * len(devices)
        self.exchange = SequenceExchange(len(devices), run.split.mode, partial=run.split.partial, update=run.split.update)
        self.options = [{**args["transformer_options"], "optimized_attention_override": run.split.override(self.exchange.rank(rank))}
                        for rank in range(len(devices))]
        self.last = len(run.models[0].blocks) - 1
        # Autograd modes belong to a thread; the other ranks take the caller's.
        self.inference = torch.is_inference_mode_enabled()
        self.grad = torch.is_grad_enabled()
        counts = tuple(b - a for a, b in self.bounds)
        run.split.ran[(run.split.mode, tuple(str(device) for device in devices), counts)] += 1
        # The caller's allocation graph stops recording while ranks share blocks. Memory it
        # hands out is mapped for its device alone, so a peer can neither write a share's
        # keys into it nor free it from another thread, and it serves any allocation the
        # thread makes on its stream handle, whichever device that is for.
        graph = dinkster_inference.model_prefetch.MALLOC_GRAPHS.get(threading.get_ident())
        self.graph = graph if graph is not None and graph._comfy_active else None
        if self.graph is not None:
            self.graph.pause()
            self.graph._comfy_active = False

    def _record(self) -> None:
        graph, self.graph = self.graph, None
        if graph is not None:
            graph._comfy_active = True
            graph.resume()

    def _take(self, rank: int) -> None:
        """Rank `rank` takes its share, on its own thread: memory a thread allocates
        belongs to the allocation graph recording on that thread, which is its device's."""
        rows, t_emb, rope, segments, options = self.whole
        (a, b), device = self.bounds[rank], self.run.devices[rank]
        self.shares[rank] = rows[a:b].to(device)
        self.t_emb[rank] = t_emb.to(device)
        self.rope[rank] = rope[:, a:b].to(device)
        self.segments[rank] = _cut_segments(segments, a, b, device)
        if rank:
            self.queues[rank] = dinkster_inference.model_prefetch.make_prefetch_queue(
                list(self.run.models[rank].blocks), device, options)

    def _guarded(self, rank: int, index: int, call):
        """A rank's block: a failure ends the exchange, and the last block leaves it."""
        handle = self.exchange.rank(rank)
        try:
            out = call()
        except BaseException as error:
            handle.__exit__(type(error), error, None)
            raise
        if index == self.last:
            handle.__exit__(None, None, None)
        return out

    def _rank(self, rank: int, index: int):
        device = self.run.devices[rank]
        block = self.run.models[rank].blocks[index]
        with torch.inference_mode(self.inference), torch.set_grad_enabled(self.grad):
            if self.shares[rank] is None:
                self._take(rank)
            dinkster_inference.model_prefetch.prefetch_queue_pop(self.queues[rank], device, block, malloc_scope="block")
            out = block(self.shares[rank], self.t_emb[rank], self.segments[rank], self.rope[rank],
                        transformer_options={**self.options[rank], "block_index": index})
            if index == self.last:
                dinkster_inference.model_prefetch.prefetch_queue_pop(self.queues[rank], device, None, malloc_scope="block")
            return out

    def block(self, index: int, original_block, args: dict) -> None:
        run = self.run
        for rank in range(1, len(run.devices)):
            run.pool.submit(run.devices[rank], self._guarded, rank, index, functools.partial(self._rank, rank, index))
        outputs: list = [None] * len(run.devices)
        errors = []
        def first():
            # Under the guard like every rank's: the peers wait for this rank's keys, and
            # only the end of the exchange releases them when it has none to give.
            if self.shares[0] is None:
                self._take(0)
            return original_block({
                **args, "img": self.shares[0], "t_emb": self.t_emb[0], "mod_segments": self.segments[0],
                "rope_freqs": self.rope[0], "transformer_options": {**self.options[0], "block_index": index}})["img"]

        try:
            outputs[0] = self._guarded(0, index, first)
        except BaseException as error:
            errors.append(error)
        for rank in range(1, len(run.devices)):
            outputs[rank], error = run.pool.get_result(run.devices[rank])
            if error is not None:
                errors.append(error)
        self.whole = None
        if errors:
            self._record()
            raise next((error for error in errors if not isinstance(error, SequenceExchangeEnded)), errors[0])
        self.shares = outputs

    def join(self) -> torch.Tensor:
        """The caller's rows, holding every rank's. A block changes its rows in place, so
        the first rank's are there already and nothing the caller's allocation graph would
        record outlives the blocks. A peer cannot write into that graph's memory: its rows
        arrive beside it and are copied in."""
        rows = self.rows
        for (a, b), share in zip(self.bounds, self.shares):
            mine = rows[a:b]
            if share.device != mine.device or share.data_ptr() != mine.data_ptr():
                mine.copy_(share.to(rows.device))
        self._record()
        return rows


class _Count(dict):
    def __missing__(self, key):
        return 0


class SequenceSplit:
    """The state `split_sequence` registers on a model patcher."""

    def __init__(self, mode, partial, update, attend=None):
        self.mode = mode
        self.partial = partial
        self.update = update
        self.attend = attend
        # (exchange, devices, rows per device) -> forwards that ran so.
        self.ran: dict[tuple, int] = _Count()

    def override(self, rank):
        """What a rank's blocks call their attention through: `rank`, the exchange's
        handle, which runs the function it is handed over the keys of all ranks. With a
        whole attention given, the handle is handed that in place of the model's."""
        attend = self.attend
        if attend is None:
            return rank

        def chosen(q, k, v, heads, **kwargs):
            return attend(q, k, v, scale=kwargs.get("scale"))

        return lambda func, *args, **kwargs: rank(chosen, *args, **kwargs)

    def calc_cond_batch(self, executor, model, conds, x_in, timestep, model_options):
        clones = model_options.get("multigpu_clones")
        pool = model_options.get("multigpu_thread_pool")
        if not clones or len(clones) < 2 or pool is None:
            raise SplitRefused("a sequence split needs a copy of the model on a second device "
                               "(multigpu.create_multigpu_deepclones before split_sequence)")
        options = {key: value for key, value in model_options.items() if key != "multigpu_clones"}
        options["transformer_options"] = {**model_options.get("transformer_options", {}), RUN: _Run(self, clones, pool)}
        return executor(model, conds, x_in, timestep, options)

    def block(self, args: dict, extra: dict) -> dict:
        options = args["transformer_options"]
        forward = args["img"]
        if isinstance(forward, torch.Tensor):
            run = options.get(RUN)
            if run is None:
                raise SplitRefused("the forward did not come through the sampler's calc_cond_batch")
            if options.get("torus"):
                raise SplitRefused("seamless tiling is not split")
            forward = _Forward(run, forward, args)
        index = options["block_index"]
        forward.block(index, extra["original_block"], args)
        return {"img": forward.join() if index == forward.last else forward}


# Ring's part kernel in `dinkster_kitchen`, by the name a caller asks for it with.
RING_KERNELS = {"bf16": "ring_partial_bf16", "ck_int8": "ring_partial_ck_int8"}


def _kitchen_ring(kernel):
    """`dinkster_kitchen`'s part kernel for `kernel` and its update kernel."""
    if kernel not in RING_KERNELS:
        raise SplitRefused(f"unknown Ring kernel {kernel!r}; expected one of {', '.join(map(repr, RING_KERNELS))}")
    try:
        import dinkster_kitchen

        return getattr(dinkster_kitchen, RING_KERNELS[kernel]), dinkster_kitchen.ring_update
    except (ImportError, AttributeError) as error:
        raise SplitRefused(f"Ring's {kernel} kernel is dinkster_kitchen's {RING_KERNELS[kernel]} with its ring_update, "
                           f"and this process cannot use them ({error})") from error


def split_sequence(model, mode="ulysses", partial=None, update=None, *, attend=None, kernel=None):
    """A clone of `model` whose MiniMax-H3 forward is split by rows over its devices, and
    the record of how its forwards ran.

    `mode` is the exchange, "ulysses" or "ring". Ring needs `partial`, the kernel that
    attends over one part of a row's keys and returns the log of the row's weight there,
    and takes `update`, the kernel that joins the parts, as
    `sequence_exchange.SequenceExchange` describes them. With `kernel`, "bf16" or
    "ck_int8", Ring runs `dinkster_kitchen`'s part kernel of that name and its update
    kernel in place of each of the two that is not given; one that is given is used as
    given. Nothing else selects a kernel: Ring without `partial` and without `kernel` is
    refused, and so is a `kernel` whose package or function this process does not have.
    Ulysses takes `attend`, the whole attention a rank runs for its heads over the tokens
    of all ranks: `attend(q, k, v, scale=None)` on [B, H, S, D], returning [B, H, S, D].
    Without it a rank runs the attention function the model passes.
    """
    from dinkster_inference.ldm.minimax.model import MiniMaxH3Model

    if mode not in ("ulysses", "ring"):
        raise SplitRefused(f"unknown sequence split {mode!r}; expected 'ulysses' or 'ring'")
    if kernel is not None:
        if mode != "ring":
            raise SplitRefused("a kernel names Ring's part kernel; Ulysses takes its whole attention as attend")
        if partial is None or update is None:
            bound = _kitchen_ring(kernel)
            partial = bound[0] if partial is None else partial
            update = bound[1] if update is None else update
        elif kernel not in RING_KERNELS:
            _kitchen_ring(kernel)
    if mode == "ring" and partial is None:
        raise SplitRefused("Ring needs an attention kernel that returns a row's log weight")
    if mode == "ring" and attend is not None:
        raise SplitRefused("Ring attends through its part kernel and takes no whole attention")
    diffusion_model = model.get_model_object("diffusion_model")
    if not isinstance(diffusion_model, MiniMaxH3Model):
        raise SplitRefused(f"{type(diffusion_model).__name__} is not a MiniMax-H3 model")
    replaced = model.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
    if any(key[0] == "double_block" for key in replaced):
        raise SplitRefused("the model already has a block replacement")
    model = model.clone()
    split = SequenceSplit(mode, partial if mode == "ring" else None, update if mode == "ring" else None, attend)
    for index in range(len(diffusion_model.blocks)):
        model.set_model_patch_replace(split.block, "dit", "double_block", index)
    model.add_wrapper_with_key(dinkster_inference.patcher_extension.WrappersMP.CALC_COND_BATCH, RUN, split.calc_cond_batch)
    return model, split
