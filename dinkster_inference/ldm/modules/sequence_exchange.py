"""Self-attention of one sequence whose tokens are divided among ranks.

A rank is one device's copy of a model running a share of a sequence's tokens. Every
layer but attention needs a token alone; attention needs every token's keys and values.
A SequenceExchange gives the ranks of one forward that: each rank passes the queries,
keys and values of its own tokens and gets the attention output for them.

Two exchanges:

- "ulysses": each rank runs whole attention over all tokens for a share of the heads.
  A head is computed as one device computes it, by whatever function is given.
- "ring": each rank keeps its queries and attends over each rank's keys in turn, its
  own first and then those of the rank before it, and the one before that. Each part
  is normalized over its own keys, and the rank joins the parts in FP32 by the weight
  each part's keys have in a row, then rounds once to the type of the queries. This
  is the computation of dinkster-runtime's Ring. It needs a kernel that returns that
  weight with a part: `flash_part` for BF16, `packed_rows` around the runtime's INT8
  part kernel for INT8. Given the runtime's update kernel as well, it joins the parts
  with that, as the runtime does, and otherwise with Torch operations that compute
  the same.

  Keys and values pass around the ring as the runtime passes them: at every step each
  rank takes, from the rank before it alone, the keys that rank attends over at that
  step, while it attends over the keys it holds. A rank's keys so reach every rank in
  one hop after another, and no rank copies from a rank that is not its neighbor. They
  pass in their own type, as contiguous rows of packed heads, each hop one copy of
  memory between two devices. A rank on a GPU takes them into two slots in turn, the
  one it is not attending over, so beside its own keys it holds the keys of two ranks
  however many ranks there are.

The ranks of one exchange each call from a thread of their own, with the rank's device
current, and make the same attention calls in the same order. Rank order is token order:
rank 0 holds the first tokens. Ranks may hold different counts of tokens, and the heads
need not divide by the ranks. Tensors a rank passes are on its device, written on the
stream that is current there for the calling thread.

A rank that raises ends the exchange for all: a rank waiting for its peers raises
SequenceExchangeEnded instead of waiting. The exchange holds no tensor between calls.
"""

import contextlib
import math
import threading

import torch

_MISSING = object()


class SequenceExchangeEnded(RuntimeError):
    """Another rank failed, the ranks disagreed, or the exchange was cancelled."""


def flash_part(q, k, v, scale=None):
    """Torch's FlashAttention of q over part of a row's keys, as Ring takes a part.

    q [B, H, Sq, D], k and v [B, H, Sk, D] on a CUDA device. Returns the output
    [B, H, Sq, D], normalized over these keys, and the natural log of the sum of exp of
    each row's scaled scores [B, H, Sq] in FP32.
    """
    out, lse = torch.ops.aten._scaled_dot_product_flash_attention.default(q, k, v, 0.0, False, False, scale=scale)[:2]
    return out, lse


def packed_rows(partial):
    """A part kernel that takes rows of packed heads, as Ring calls a part kernel.

    `partial(q, k, v) -> (out, lse)` takes q [B, Sq, H, D], k and v [B, Sk, H, D] whose
    heads lie one after another in memory, and returns out in that layout and lse
    [B, H, Sq]: dinkster-runtime's INT8 part kernel as `ck_int8_partial` calls it. Rows
    that a model made from one projection are packed already and pass as they are. For
    one batch that kernel also takes tensors that hold each head's rows together, as
    views, and those pass as they are too. Anything else is copied. The kernel scales
    scores by the root of the head width and takes no other scale.
    """
    def part(q, k, v, scale=None):
        if scale is not None and abs(scale * math.sqrt(q.shape[-1]) - 1.0) > 1e-6:
            raise ValueError(f"this part kernel scales scores by the root of the head width, not by {scale}")
        by_head = q.shape[0] == 1 and all(t.stride(3) == 1 and t.stride(2) == t.shape[3] for t in (q, k, v))
        rows = [t.transpose(1, 2) for t in (q, k, v)] if by_head else [_packed(t) for t in (q, k, v)]
        out, lse = partial(*rows)
        return out.transpose(1, 2), lse
    return part


def _packed(tensor):
    """[B, H, S, D] as rows of packed heads [B, S, H, D], copied unless it lies so already."""
    rows = tensor.transpose(1, 2)
    if rows.stride(3) == 1 and (rows.shape[2] == 1 or rows.stride(2) == rows.shape[3]):
        return rows
    return rows.contiguous()


_SIDE = threading.local()


def _device(tensor):
    """The device a rank's work on `tensor` is queued on."""
    return tensor.device


def _compute(device):
    """The stream the calling thread computes on, on `device`."""
    return torch.cuda.current_stream(device)


def _side(device):
    """The calling thread's stream beside the one it computes on, for `device`."""
    streams = _SIDE.__dict__.setdefault("streams", {})
    if device not in streams:
        streams[device] = torch.cuda.Stream(device=device)
    return streams[device]


def _written(device):
    """An event that passes once what the calling thread has queued on `device` has run."""
    if device.type != "cuda":
        return None
    return _compute(device).record_event()


@contextlib.contextmanager
def _queueing(there, here):
    """Makes `there` and `here` the streams the calling thread queues on, each on its device."""
    with torch.cuda.stream(there), torch.cuda.stream(here):
        yield


def _blank(like, rows, device):
    """Memory on `device` for up to `rows` rows of every batch of `like`, taken on the
    stream the calling thread queues on there."""
    return torch.empty(like.shape[0] * rows * like.shape[2] * like.shape[3], dtype=like.dtype, device=device)


def _copy(taken, sent):
    """Queues one copy of memory from `sent` into `taken`. It runs on the stream the
    calling thread queues on, on the device that holds `sent`, behind what its stream on
    the device of `taken` has queued by now, and what that stream queues next runs behind
    it."""
    taken.copy_(sent, non_blocking=True)


def _fetch(rows, written, device, slot, room):
    """Starts copying the rows a neighbor holds to `device`. Returns them, an event that
    passes once they have arrived, an event that passes once the neighbor's rows have
    been read, and the stream that waits before the arrived rows are written again or
    let go. Events and stream are None when nothing is queued.

    Between GPUs the rows arrive in `slot`, a list this fills the first time with memory
    for `room` rows and that the caller hands back for the rows after the next. `rows`
    are contiguous, so each is one copy of memory between the devices and no kernel of
    either. The copy runs on streams of the calling thread's own beside both devices'
    work: it waits for `written` and for what the caller made the slot's stream wait
    for, and neither device's computation waits for it, so a rank computes over the
    keys it holds while the next arrive.

    Memory is used here on streams other than the one it is taken on and given back to,
    and nothing but events orders that. Before a slot is written again or let go, the
    caller makes its stream wait for the part that read it and for the neighbor's copy
    out of it. A forward queued far ahead of the devices therefore holds two slots, and
    not a slot for every step of every call.
    """
    source = _device(rows[0])
    if device.type != "cuda" or source.type != "cuda":
        if written is not None:
            written.synchronize()
        arrived = [tensor.to(device) for tensor in rows]
        return arrived, None, None, _compute(device) if device.type == "cuda" and source != device else None
    there, here = _side(source), _side(device)
    # Changing a thread's stream on another device is slow next to a copy's own call, so
    # the streams are changed once for a slot's memory and every copy into it.
    with _queueing(there, here):
        if not slot:
            slot.extend(_blank(tensor, room, device) for tensor in rows)
        # The front of a slot, so that rows of any count lie as one contiguous run of memory.
        arrived = [buffer[:tensor.numel()].view(tensor.shape) for buffer, tensor in zip(slot, rows)]
        if written is not None:
            there.wait_event(written)
        for sent, taken in zip(rows, arrived):
            if sent.numel():
                _copy(taken, sent)
    return arrived, here.record_event(), there.record_event(), here


def _settle(device=None):
    """Waits until the copies the calling thread started have run, and for a Ring rank
    on a GPU until everything queued on its device has. A rank that fails drops its rows
    without the waits that order a copy before them: its own copies would write to
    memory, and a neighbor's read from memory, that something else has taken."""
    for stream in _SIDE.__dict__.get("streams", {}).values():
        stream.synchronize()
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)


def _shares(count, ranks):
    """The (start, end) of each rank's share of `count`, earlier ranks holding the larger."""
    base, extra = divmod(count, ranks)
    bounds = [0]
    for rank in range(ranks):
        bounds.append(bounds[-1] + base + (1 if rank < extra else 0))
    return list(zip(bounds[:-1], bounds[1:]))


class SequenceExchange:
    """The attention exchange of the ranks of one forward.

    mode: "ulysses" or "ring".
    partial: for "ring", the part kernel: `partial(q, k, v, scale) -> (out, lse)` as
        `flash_part` takes and returns them.
    update: for "ring", optionally the kernel that joins a part into what a rank has
        accumulated, `update(acc, acc_lse, part, lse, step, out)` as dinkster-runtime's
        `dk_lse_ring_update_bf16` does: acc [B, S, H, D] and acc_lse [B, H, S] in FP32
        updated in place and set by step 0, part and `out` rows of packed heads
        [B, S, H, D] in the type of the queries, `out` given with the last part and
        written with the rounded result.
    timeout: seconds a rank waits for its peers before it ends the exchange, or None
        to wait until they arrive or the exchange ends.
    attend: for "ulysses", optionally the whole attention a rank runs for its heads over
        the tokens of all ranks: `attend(q, k, v, scale=None) -> out`, all [B, H, S, D].
        A rank called as the library's attention override runs it in place of the function
        the layer hands over, and passes it the layer's `scale` and none of its other
        keyword arguments. An attention function given with a call to
        `SequenceRank.attention` runs instead of it for that call.
    """

    def __init__(self, ranks, mode="ulysses", partial=None, update=None, timeout=None, *, attend=None):
        if ranks < 1:
            raise ValueError("a sequence exchange needs at least one rank")
        if mode not in ("ulysses", "ring"):
            raise ValueError(f"unknown sequence exchange {mode!r}; expected 'ulysses' or 'ring'")
        if (mode == "ring") != (partial is not None) or (update is not None and mode != "ring"):
            raise ValueError("a Ring exchange, and no other, takes the kernel that attends over part of a row's keys")
        if attend is not None and (mode != "ulysses" or not callable(attend)):
            raise ValueError("a Ulysses exchange, and no other, takes the whole attention a rank runs, as a callable")
        self.ranks = ranks
        self.mode = mode
        self.attend = attend
        self.partial = partial
        self.update = update
        self.timeout = timeout
        self.error = None
        self._ended = False
        self._cond = threading.Condition()
        self._slots = {}
        self._taken = {}
        self._finished = [None] * ranks
        self._handles = [SequenceRank(self, index) for index in range(ranks)]

    def rank(self, index):
        """The handle rank `index` calls its attention through."""
        return self._handles[index]

    def abort(self, error=None):
        """Ends the exchange: every rank waiting in it, and every later call, raises."""
        with self._cond:
            self._end(error)

    def _end(self, error):
        if not self._ended:
            self._ended = True
            self.error = error
            self._slots.clear()
            self._taken.clear()
            self._cond.notify_all()

    def _raise_ended(self):
        if self.error is None:
            raise SequenceExchangeEnded("the sequence exchange was cancelled")
        raise SequenceExchangeEnded(f"the sequence exchange ended: {self.error}") from self.error

    def _finish(self, rank, calls):
        with self._cond:
            self._finished[rank] = calls
            self._cond.notify_all()

    def _meet(self, rank, key, value):
        """Leaves `value` for the peers and returns every rank's, in rank order."""
        with self._cond:
            if self._ended:
                self._raise_ended()
            slot = self._slots.setdefault(key, [_MISSING] * self.ranks)
            slot[rank] = value
            self._cond.notify_all()
            while True:
                if self._ended:
                    self._raise_ended()
                absent = [peer for peer in range(self.ranks) if slot[peer] is _MISSING]
                if not absent:
                    break
                gone = [peer for peer in absent if self._finished[peer] is not None]
                if gone:
                    error = SequenceExchangeEnded(
                        f"rank {gone[0]} finished after {self._finished[gone[0]]} attention calls "
                        f"and rank {rank} made another")
                elif not self._cond.wait(self.timeout):
                    error = SequenceExchangeEnded(
                        f"rank {rank} waited {self.timeout} s for rank {absent[0]} at attention call {key[0]}")
                else:
                    continue
                self._end(error)
                raise error
            self._taken[key] = self._taken.get(key, 0) + 1
            if self._taken[key] == self.ranks:
                del self._slots[key], self._taken[key]
            return slot


class SequenceRank:
    """One rank's side of a SequenceExchange.

    Calling it has the signature of `transformer_options["optimized_attention_override"]`,
    so a model runs a rank's share of the tokens unchanged. As a context manager around
    the rank's forward it ends the exchange when the forward raises and tells the peers
    when it returns.
    """

    def __init__(self, exchange, index):
        self.exchange = exchange
        self.index = index
        self.calls = 0

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        if error is not None:
            self.exchange.abort(error)
        else:
            self.exchange._finish(self.index, self.calls)
        return False

    def __call__(self, func, q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False,
                 skip_output_reshape=False, **kwargs):
        if mask is not None:
            raise ValueError("a sequence exchange runs attention without a mask")
        if kwargs.get("enable_gqa", False):
            raise ValueError("a sequence exchange runs attention with as many key heads as query heads")
        if not skip_reshape:
            b, _, inner = q.shape
            q, k, v = (t.view(b, -1, heads, inner // heads).transpose(1, 2) for t in (q, k, v))

        def attend(q, k, v):
            return func(q, k, v, q.shape[1], attn_precision=attn_precision, skip_reshape=True,
                        skip_output_reshape=True, **kwargs)

        # An exchange that was given its whole attention runs that, not what the layer hands over.
        out = self.attention(q, k, v, attend if self.exchange.attend is None else None, scale=kwargs.get("scale"))
        if skip_output_reshape:
            return out
        return out.transpose(1, 2).reshape(out.shape[0], out.shape[2], -1)

    def attention(self, q, k, v, attend=None, scale=None):
        """The attention output [B, H, S, D] for this rank's tokens.

        q, k and v are [B, H, S, D] for the S tokens this rank holds. `attend(q, k, v)`
        is the attention one device would run, returning [B, H, S, D]; "ulysses" calls
        it for this rank's heads over the tokens of all ranks, and without it the whole
        attention the exchange was given, with `scale`. "ring" runs the exchange's part
        kernel and not `attend`.
        """
        exchange = self.exchange
        try:
            if q.shape != k.shape or q.shape != v.shape:
                raise ValueError(
                    f"a rank passes queries, keys and values of its own tokens; got {tuple(q.shape)}, "
                    f"{tuple(k.shape)} and {tuple(v.shape)}")
            call = self.calls
            self.calls += 1
            if exchange.mode == "ring":
                return self._ring(call, q, k, v, scale)
            if attend is None:
                given = exchange.attend
                if given is None:
                    raise ValueError("a Ulysses exchange needs the attention function a rank runs")

                def attend(q, k, v):
                    return given(q, k, v, scale=scale)
            return self._ulysses(call, q, k, v, attend)
        except SequenceExchangeEnded:
            _settle(_device(q) if exchange.mode == "ring" else None)
            raise
        except BaseException as error:
            exchange.abort(error)
            _settle(_device(q) if exchange.mode == "ring" else None)
            raise

    def _same_layout(self, call, shapes):
        """Ends the exchange unless every rank passed the same batch, heads, width and type."""
        mine = shapes[self.index]
        for rank, theirs in enumerate(shapes):
            if (theirs[0][:2], theirs[0][3], theirs[1]) != (mine[0][:2], mine[0][3], mine[1]):
                raise ValueError(
                    f"attention call {call}: rank {rank} passed {tuple(theirs[0])} {theirs[1]} "
                    f"and rank {self.index} {tuple(mine[0])} {mine[1]}")

    def _ulysses(self, call, q, k, v, attend):
        exchange = self.exchange
        device = q.device
        parts = exchange._meet(self.index, (call, "tokens"), (q, k, v))
        self._same_layout(call, [(part[0].shape, part[0].dtype) for part in parts])
        counts = [part[0].shape[2] for part in parts]
        first, last = _shares(q.shape[1], exchange.ranks)[self.index]
        if last > first:
            # All tokens, in token order, for this rank's heads.
            mine = [torch.cat([part[at][:, first:last].to(device) for part in parts], dim=2) for at in range(3)]
        else:
            out = q.new_empty((q.shape[0], 0, sum(counts), q.shape[3]))
        del parts, q, k, v
        # A peer's last pull can queue on this rank's compute stream. Have all
        # ranks issue their pulls before any launches attention, without waiting
        # for the devices to finish them.
        exchange._meet(self.index, (call, "issued"), None)
        if last > first:
            out = attend(*mine)
            del mine
        outs = exchange._meet(self.index, (call, "heads"), out)
        del out
        start = sum(counts[:self.index])
        end = start + counts[self.index]
        # All heads, in head order, for this rank's tokens.
        return torch.cat([out[:, :, start:end].to(device) for out in outs], dim=1)

    def _ring(self, call, q, k, v, scale):
        exchange = self.exchange
        ranks = exchange.ranks
        device = _device(q)
        # A neighbor takes rows of packed heads [B, S, H, D]. A model's keys may be slices of
        # a wider buffer, and it may write to them again; they are copied here, packed, on
        # the device that holds them, so that what crosses to another device is one copy of
        # memory that nothing else writes.
        rows = [tensor.transpose(1, 2) for tensor in (k, v)]
        landed = home = None
        if device.type == "cuda" and ranks > 1:
            rows = [tensor.clone(memory_format=torch.contiguous_format) for tensor in rows]
            home = _compute(device)
        parts = exchange._meet(self.index, (call, "keys", 0), (rows, _written(device), None))
        self._same_layout(call, [(part[0][0].transpose(1, 2).shape, part[0][0].dtype) for part in parts])
        counts = [part[0][0].shape[1] for part in parts]
        if sum(counts) == 0:
            raise ValueError(f"attention call {call}: no rank holds a token")
        before, after = (self.index - 1) % ranks, (self.index + 1) % ranks
        # At step s a rank holds the keys of the rank s places before it: its own, then
        # what the rank before it held a step earlier. A rank without tokens has no part,
        # and one without queries takes none, but both pass on what they hold.
        attended = [step for step in range(ranks) if q.shape[2] > 0 and counts[(self.index - step) % ranks] > 0]
        out = lse = joined = None
        if attended and exchange.update is not None:
            b, h, tokens, d = q.shape
            out = q.new_empty((b, tokens, h, d), dtype=torch.float32)
            lse = q.new_empty((b, h, tokens), dtype=torch.float32)
            joined = q.new_empty((b, tokens, h, d))
        # The two slots keys arrive in, by the step they are attended over, odd or even,
        # and the most rows each will hold.
        slots = [[], []]
        room = [max([counts[(self.index - step) % ranks] for step in range(1, ranks) if step % 2 == odd], default=0)
                for odd in (0, 1)]
        # What the rank before holds and the event after which it is written, and the
        # event after which the rank after has read what this rank held a step ago.
        sent, written, reader = parts[before][0], parts[before][1], None
        del parts
        previous = None
        for step in range(ranks):
            taken = None
            if step + 1 < ranks:
                # What this rank held a step ago is written again by the copy after this
                # one, or let go: its stream waits for the neighbor that read it.
                if previous is not None and previous[1] is not None and reader is not None:
                    previous[1].wait_event(reader)
                previous = None
                # The keys for the next step start on their way before the part over the
                # keys held now.
                taken = _fetch(sent, written, device, slots[(step + 1) % 2], room[(step + 1) % 2])
            if step in attended:
                if step == 0:
                    keys, values = k, v
                else:
                    if landed is not None:
                        _compute(device).wait_event(landed)
                    keys, values = (tensor.transpose(1, 2) for tensor in rows)
                part, weight = exchange.partial(q, keys, values, scale)
                del keys, values
                if step > 0 and landed is not None:
                    # The stream the rows arrived on waits for the part that read them.
                    home.wait_event(_written(device))
                if exchange.update is not None:
                    exchange.update(out, lse, _packed(part), weight.contiguous(), attended.index(step),
                                    joined if step == attended[-1] else None)
                else:
                    part = part.float()
                    if out is None:
                        out, lse = part, weight
                    else:
                        # A part counts for the share of a row's weight its keys hold. A row whose
                        # part has no weight keeps what it has, and one that had none takes the part.
                        most = torch.maximum(lse, weight)
                        old, new = torch.exp(lse - most), torch.exp(weight - most)
                        total = (old + new).clamp_min(1e-30)
                        both = (old.unsqueeze(-1) * out + new.unsqueeze(-1) * part) * (1.0 / total).unsqueeze(-1)
                        keep = ~torch.isfinite(weight)
                        take = ~torch.isfinite(lse) & ~keep
                        out = torch.where(keep.unsqueeze(-1), out, torch.where(take.unsqueeze(-1), part, both))
                        lse = torch.where(keep, lse, torch.where(take, weight, most + torch.log(total)))
                del part, weight
            if taken is not None:
                # Every rank has started its copy: each tells the rank after it what it
                # now holds, and the rank before it that what that rank held has been read.
                # A rank keeps the rows it copies from until here, so that a rank that
                # fails still finds them when it waits for its copies.
                arrived, arrives, copied, arrival_home = taken
                parts = exchange._meet(self.index, (call, "keys", step + 1),
                                       (arrived if step + 2 < ranks else None, arrives, copied))
                previous = (rows, home)
                rows, landed, home = arrived, arrives, arrival_home
                sent, written, reader = parts[before][0], parts[before][1], parts[after][2]
                del parts, taken, arrived
        # What this rank held at the step before the last was read by the rank after it.
        if previous is not None and previous[1] is not None and reader is not None:
            previous[1].wait_event(reader)
        del previous, rows, slots, sent
        if not attended:
            return q.new_empty(q.shape)
        if exchange.update is not None:
            return joined.transpose(1, 2)
        return out.to(q.dtype)
