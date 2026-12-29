"""Run a model's block replacements on the sampler's persistent device workers.

For Kitchen, pass attend=attend_bf16 or int8_attention to Ulysses. For Ring,
kernel="bf16" or "ck_int8" supplies only the missing partial and update
callbacks. Without a name, Ring requires partial and can merge in Torch.
Only the split blocks see these callbacks, never the model's input encoders.
"""

import threading
from collections import Counter

import torch

from dinkster_inference import model_prefetch, patcher_extension
from dinkster_inference.ldm.modules.sequence_exchange import SequenceExchange, SequenceExchangeEnded


class SplitRefused(RuntimeError):
    """The forward cannot run split; nothing ran in its place."""


class SequenceRun:
    def __init__(self, split, clones, pool):
        self.split = split
        self.devices = list(clones)
        self.models = [patcher.model.diffusion_model for patcher in clones.values()]
        self.pool = pool
        # A worker whose device setup failed returns errors without entering the
        # submitted function. Find that out before any peer waits in attention.
        for device in self.devices[1:]:
            pool.submit(device, threading.get_ident)
            _, error = pool.get_result(device)
            if error is not None:
                raise error


class SequenceSplit:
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
        options["transformer_options"] = {**model_options.get("transformer_options", {}), self.key: SequenceRun(self, clones, pool)}
        return executor(model, conds, x_in, timestep, options)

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

    def _rank(self, rank, exchange, index, original, args):
        device = self.run.devices[rank]
        with exchange.rank(rank) as handle, torch.inference_mode(self.inference), torch.set_grad_enabled(self.grad):
            if self.inputs[rank] is None:
                local = self.take(rank, device, args)
                for name, rows in self.rows.items():
                    a, b = self.bounds[name][rank]
                    local[name] = rows.narrow(self.dim, a, b - a).to(device)
                self.inputs[rank] = local
                # The outer runner selects the same cast granularity for all ranks.
                if rank and self.options[rank].get("_block_prefetch", True):
                    self.queues[rank] = model_prefetch.make_prefetch_queue(list(self.blocks[rank]), device, self.options[rank])
            options = {**self.options[rank], "block_index": index, "optimized_attention_override": handle}
            local = self.inputs[rank]
            if rank:
                block = self.blocks[rank][index]
                model_prefetch.prefetch_queue_pop(self.queues[rank], device, block, malloc_scope="block")
                result = self.peer(block, local, options)
                if index == self.last:
                    model_prefetch.prefetch_queue_pop(self.queues[rank], device, None, malloc_scope="block")
            else:
                result = original({**args, **local, "transformer_options": options})
            if not handle.calls:
                raise SplitRefused("the block bypassed sequence attention")
            local.update(result)

    def block(self, index, original, args):
        run = self.run
        split = run.split
        exchange = SequenceExchange(len(run.devices), split.mode, partial=split.partial, update=split.update, attend=split.attend)
        # Peer copies must not target the caller's device-private allocation graph.
        graph = model_prefetch.MALLOC_GRAPHS.get(threading.get_ident())
        if graph is not None and graph._comfy_active:
            graph.pause()
            graph._comfy_active = False
        else:
            graph = None
        try:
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
            for name, rows in self.rows.items():
                for (a, b), local in zip(self.bounds[name], self.inputs):
                    mine = rows.narrow(self.dim, a, b - a)
                    share = local[name]
                    if share.device != mine.device or share.data_ptr() != mine.data_ptr():
                        mine.copy_(share.to(rows.device))
            if self.final_group:
                counts = tuple(sum(b - a for a, b in spans) for spans in zip(*self.bounds.values()))
                split.ran[(split.mode, tuple(map(str, run.devices)), counts)] += 1
            return self.rows
        finally:
            if graph is not None:
                graph._comfy_active = True
                graph.resume()
