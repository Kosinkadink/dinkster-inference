"""Run a model's block replacements on the sampler's persistent device workers.

For Kitchen, pass attend=attend_bf16 or int8_attention to Ulysses. For Ring,
kernel="bf16" or "ck_int8" supplies only the missing partial and update
callbacks. Without a name, Ring requires partial and can merge in Torch.
Only the split blocks see these callbacks, never the model's input encoders.

A peer's worker waits for its device after every job. Normally a peer runs each block
as a job, so every rank's device is idle when a block is queued. With the transformer
option "sequence_group_jobs" a peer runs all blocks of a group as one job on one
exchange: the ranks meet only in attention, and each queues a block while its device
still runs the one before. That holds only while every block of every rank is on its
device. A rank that still sends its card weights would send them beside the exchange's
copies, both slower for sharing the card's link, so such a group runs a job a block.

In such a group every rank's thread queues work at once, and the threads pass the
interpreter between them at every operation. With "sequence_rank_turns" one rank's thread
queues at a time and passes its turn only where it waits for the others in attention. The
devices run what is queued as before. Four-rank H3 Ring defaults to both options;
explicit transformer options take precedence.
"""

import contextlib
import threading
from collections import Counter

import torch

from dinkster_inference import model_management, model_prefetch, patcher_extension
from dinkster_inference.ldm.modules.sequence_exchange import SequenceExchange, SequenceExchangeEnded, _written


class SplitRefused(RuntimeError):
    """The forward cannot run split; nothing ran in its place."""


def _on_device(blocks, device):
    """Whether every weight of these blocks is on `device`: the parameters and buffers of a
    module without a VBAR slot, and every VBAR page of a module with one."""
    page = 32 << 20
    residency = {}
    for block in blocks:
        for module in block.modules():
            slot = getattr(module, "_v", None)
            if slot is None:
                for tensors in (module._parameters, module._buffers):
                    for tensor in tensors.values():
                        if tensor is not None and tensor.device != device and (
                                tensor.device.type != "cpu" or device.type != "cpu"):
                            return False
                continue
            vbar, address, length = slot
            if vbar not in residency:
                residency[vbar] = vbar.get_residency()
            first = (address - vbar.base_addr) // page
            stop = (address - vbar.base_addr + length + page - 1) // page
            pages = residency[vbar][first:stop]
            if len(pages) != stop - first or not all(flag & 1 for flag in pages):
                return False
    return True


class _Turn:
    """The one rank of a block group whose thread queues work."""

    def __init__(self):
        self._lock = threading.Lock()
        self._owner = None

    def mine(self):
        return self._owner == threading.get_ident()

    def take(self):
        self._lock.acquire()
        self._owner = threading.get_ident()

    def give(self):
        self._owner = None
        self._lock.release()

    def __enter__(self):
        self.take()

    def __exit__(self, kind, error, trace):
        self.give()
        return False


class _TurnCondition(threading.Condition):
    """An exchange's condition whose waiter passes on its rank's turn while it waits."""

    def __init__(self, turn):
        super().__init__()
        self._turn = turn

    def wait(self, timeout=None):
        if not self._turn.mine():
            return super().wait(timeout)
        self._turn.give()
        try:
            return super().wait(timeout)
        finally:
            # The rank that has the turn may be on its way into this condition, so the
            # turn is waited for without it.
            held = self._release_save()
            try:
                self._turn.take()
            finally:
                self._acquire_restore(held)


class SequenceRun:
    def __init__(self, split, clones, pool, group_jobs=False, turns=False):
        self.split = split
        self.devices = list(clones)
        self.models = [patcher.model.diffusion_model for patcher in clones.values()]
        self.pool = pool
        # Whether a peer runs all blocks of a group as one job of its worker, and the
        # groups whose peers have such a job that nobody has waited for yet.
        self.group_jobs = group_jobs
        # Whether the ranks of such a group queue their work one at a time.
        self.turns = turns
        self.open = []
        # A worker whose device setup failed returns errors without entering the
        # submitted function. Find that out before any peer waits in attention.
        for device in self.devices[1:]:
            pool.submit(device, threading.get_ident)
            _, error = pool.get_result(device)
            if error is not None:
                raise error

    def close(self):
        """Ends the groups the forward left before their last block, and waits for their
        peers. Returns whether there was one."""
        left = list(self.open)
        for group in left:
            try:
                group.end(SequenceExchangeEnded("the forward left the block group before its last block"))
            except BaseException:
                # The caller raises what ended the forward.
                pass
        return bool(left)


class SequenceSplit:
    ring_turn_ranks = None

    def __init__(self, mode, partial, update, attend=None, *, kernel=None):
        if mode not in ("ulysses", "ring"):
            raise SplitRefused(f"unknown sequence split {mode!r}; expected 'ulysses' or 'ring'")
        if mode == "ring" and attend is not None:
            raise SplitRefused("Ring attends through its part kernel and takes no whole attention")
        if mode == "ulysses" and (partial is not None or update is not None or kernel is not None):
            raise SplitRefused("Ulysses takes whole attention, not Ring kernels")
        if kernel is not None:
            if kernel not in ("bf16", "ck_int8"):
                raise SplitRefused(f"unknown Ring kernel {kernel!r}; expected 'bf16' or 'ck_int8'")
            if partial is None or update is None:
                try:
                    import dinkster_kitchen

                    if partial is None:
                        partial = getattr(dinkster_kitchen, f"ring_partial_{kernel}")
                    if update is None:
                        update = dinkster_kitchen.ring_update
                except (ImportError, AttributeError) as error:
                    raise SplitRefused(f"cannot bind dinkster_kitchen Ring {kernel}: {error}") from error
            if not callable(update):
                raise SplitRefused("Named Ring attention requires a callable update")
        if mode == "ring" and not callable(partial):
            raise SplitRefused("Ring needs an attention kernel that returns a row's log weight")
        self.mode = mode
        self.partial = partial
        self.update = update
        self.attend = attend
        self.ran = Counter()

    def install(self, model, groups):
        replaced = model.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
        if any(key[0] in groups for key in replaced):
            raise SplitRefused("the model already has a block replacement")
        if not any(groups.values()):
            raise SplitRefused("the model has no blocks to split")
        model = model.clone()
        for name, blocks in groups.items():
            for index in range(len(blocks)):
                model.set_model_patch_replace(self.block, "dit", name, index)
        model.add_wrapper_with_key(patcher_extension.WrappersMP.CALC_COND_BATCH, self.key, self.calc_cond_batch)
        return model, self

    def calc_cond_batch(self, executor, model, conds, x_in, timestep, model_options):
        clones = model_options.get("multigpu_clones")
        pool = model_options.get("multigpu_thread_pool")
        if not clones or len(clones) < 2 or pool is None:
            raise SplitRefused("a sequence split needs a copy of the model on a second device "
                               "(multigpu.create_multigpu_deepclones before split_sequence)")
        options = {key: value for key, value in model_options.items() if key != "multigpu_clones"}
        transformer_options = model_options.get("transformer_options", {})
        default_turns = self.mode == "ring" and len(clones) == self.ring_turn_ranks
        run = SequenceRun(self, clones, pool, bool(transformer_options.get("sequence_group_jobs", default_turns)),
                          bool(transformer_options.get("sequence_rank_turns", default_turns)))
        options["transformer_options"] = {**transformer_options, self.key: run}
        try:
            result = executor(model, conds, x_in, timestep, options)
        except BaseException:
            run.close()
            raise
        if run.close():
            raise SplitRefused("the forward left a block group before its last block")
        return result

    def block(self, args, extra):
        options = args["transformer_options"]
        group = args["img"]
        if isinstance(group, torch.Tensor):
            run = options.get(self.key)
            if run is None:
                raise SplitRefused("the forward did not come through the sampler's calc_cond_batch")
            if options.get("torus") or options.get("chunked_attention_override"):
                raise SplitRefused("tiled or chunked attention cannot run a sequence exchange")
            group = self.group(run, args)
        return group.block(options["block_index"], extra["original_block"], args)


def _worker(job):
    # The persistent pool retains its last callable and arguments while idle.
    # Take ownership here so it cannot pin the forward's tensors between steps.
    group, rank, exchange, index, args, errors = job.pop()
    try:
        group._rank(rank, exchange, index, None, args)
    except BaseException as error:
        exchange.abort(error)
        errors.append(error)


def _group_worker(job):
    # As _worker, for every block of the group: the rank meets the others only in attention,
    # and its worker waits for its device once, after the last block.
    group, rank, exchange, args, errors = job.pop()
    try:
        with exchange.rank(rank) as handle, torch.inference_mode(group.inference), torch.set_grad_enabled(group.grad):
            with group.turn or contextlib.nullcontext():
                for index in range(group.last + 1):
                    group._step(rank, handle, index, None, args)
    except BaseException as error:
        exchange.abort(error)
        errors.append(error)


class BlockGroup:
    """Keep each rank's rows on its device until the model needs tensors again."""

    def __init__(self, run, args, blocks, bounds, dim):
        self.run = run
        self.blocks = blocks
        self.bounds = bounds
        self.dim = dim
        self.rows = {name: args[name] for name in bounds}
        self.inputs = [None] * len(run.devices)
        self.options = [args["transformer_options"].copy() for _ in run.devices]
        self.queues = [None] * len(run.devices)
        self.last = len(blocks[0]) - 1
        self.inference = torch.is_inference_mode_enabled()
        self.grad = torch.is_grad_enabled()
        self.group_jobs = run.group_jobs and all(_on_device(rank, device) for rank, device in zip(blocks, run.devices))
        # With a job a group for each peer: the one exchange of all its blocks, the first
        # rank's side of it, the peers' devices and what failed on them.
        self.exchange = None
        self.handle = None
        self.turn = None
        self.submitted = []
        self.errors = []
        # For each peer that runs the group as one job, an event that passes once its
        # copies of the forward's inputs have run.
        self.read = [None] * len(run.devices)

    def _rank(self, rank, exchange, index, original, args):
        with exchange.rank(rank) as handle, torch.inference_mode(self.inference), torch.set_grad_enabled(self.grad):
            self._step(rank, handle, index, original, args)

    def _step(self, rank, handle, index, original, args):
        device = self.run.devices[rank]
        if self.inputs[rank] is None:
            local = self.take(rank, device, args)
            for name, rows in self.rows.items():
                a, b = self.bounds[name][rank]
                local[name] = rows.narrow(self.dim, a, b - a).to(device)
            self.inputs[rank] = local
            # The outer runner selects the same cast granularity for all ranks.
            if rank and self.options[rank].get("_block_prefetch", True):
                self.queues[rank] = model_prefetch.make_prefetch_queue(list(self.blocks[rank]), device, self.options[rank])
            if rank and self.group_jobs:
                self.read[rank] = _written(device)
        options = {**self.options[rank], "block_index": index, "optimized_attention_override": handle}
        local = self.inputs[rank]
        calls = handle.calls
        if rank:
            block = self.blocks[rank][index]
            model_prefetch.prefetch_queue_pop(self.queues[rank], device, block, malloc_scope="block")
            result = self.peer(block, local, options)
            if index == self.last:
                model_prefetch.prefetch_queue_pop(self.queues[rank], device, None, malloc_scope="block")
        else:
            result = original({**args, **local, "transformer_options": options})
        if handle.calls == calls:
            raise SplitRefused("the block bypassed sequence attention")
        local.update(result)

    def end(self, error=None):
        """Waits for the peers of a group that each run it as one job, after ending their
        exchange when `error` stopped the first rank, and raises what failed."""
        if self.turn is not None and self.turn.mine():
            self.turn.give()
        if self not in self.run.open:
            return
        self.run.open.remove(self)
        if error is not None:
            self.exchange.abort(error)
            self.errors.append(error)
        for device in self.submitted:
            _, failed = self.run.pool.get_result(device)
            if failed is not None:
                self.errors.append(failed)
        if self.errors:
            raise next((failed for failed in self.errors if not isinstance(failed, SequenceExchangeEnded)), self.errors[0])

    def _joined(self):
        for name, rows in self.rows.items():
            for (a, b), local in zip(self.bounds[name], self.inputs):
                mine = rows.narrow(self.dim, a, b - a)
                share = local[name]
                if share.device != mine.device or share.data_ptr() != mine.data_ptr():
                    mine.copy_(share.to(rows.device))
        if self.final_group:
            counts = tuple(sum(b - a for a, b in spans) for spans in zip(*self.bounds.values()))
            split = self.run.split
            split.ran[(split.mode, tuple(map(str, self.run.devices)), counts)] += 1
        return self.rows

    def _block_of_group(self, index, original, args):
        """The first rank's block where each peer runs the group as one job: the peers are
        given the group with its first block and waited for after its last. A rank queues
        a block while its device still runs the one before, and nothing but attention has
        the ranks wait for each other."""
        run = self.run
        try:
            if self.exchange is None:
                split = run.split
                self.exchange = SequenceExchange(len(run.devices), split.mode, partial=split.partial,
                                                 update=split.update, attend=split.attend)
                self.handle = self.exchange.rank(0)
                run.open.append(self)
                if run.turns:
                    # The first rank queues until it waits in attention, then each peer.
                    self.turn = _Turn()
                    self.exchange._cond = _TurnCondition(self.turn)
                    self.turn.take()
                for rank, device in enumerate(run.devices[1:], 1):
                    run.pool.submit(device, _group_worker, [(self, rank, self.exchange, args, self.errors)])
                    self.submitted.append(device)
            self._step(0, self.handle, index, original, args)
            if self.read is not None:
                # The peers read the forward's inputs from this rank's device, and their
                # copies may still be queued. Outside its blocks the first rank's allocation
                # graph is active again and holds those inputs: a forward that fails there
                # lets them go before anything waits for the peers. Every peer has taken
                # its inputs by now, since this rank has met it in attention.
                waits = [(device, event) for device, event in zip(run.devices, self.read) if event is not None]
                if waits and self.turn is not None:
                    self.turn.give()
                try:
                    for device, event in waits:
                        with model_management.cuda_device_context(device):
                            event.synchronize()
                finally:
                    if waits and self.turn is not None:
                        self.turn.take()
                self.read = None
            if index != self.last:
                return {name: self for name in self.rows}
            self.exchange._finish(0, self.handle.calls)
        except BaseException as error:
            self.end(error)
            raise
        self.end()
        return self._joined()

    def block(self, index, original, args):
        run = self.run
        split = run.split
        # Peer copies must not target the caller's device-private allocation graph.
        graph = model_prefetch.MALLOC_GRAPHS.get(threading.get_ident())
        if graph is not None and graph._comfy_active:
            graph.pause()
            graph._comfy_active = False
        else:
            graph = None
        try:
            if self.group_jobs:
                return self._block_of_group(index, original, args)
            exchange = SequenceExchange(len(run.devices), split.mode, partial=split.partial, update=split.update, attend=split.attend)
            submitted = []
            errors = []
            try:
                for rank, device in enumerate(run.devices[1:], 1):
                    run.pool.submit(device, _worker, [(self, rank, exchange, index, args, errors)])
                    submitted.append(device)
                self._rank(0, exchange, index, original, args)
            except BaseException as error:
                exchange.abort(error)
                errors.append(error)
            for device in submitted:
                _, error = run.pool.get_result(device)
                if error is not None:
                    errors.append(error)
            if errors:
                raise next((error for error in errors if not isinstance(error, SequenceExchangeEnded)), errors[0])
            if index != self.last:
                return {name: self for name in self.rows}
            return self._joined()
        finally:
            if graph is not None:
                graph._comfy_active = True
                graph.resume()
