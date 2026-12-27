"""Self-attention of one sequence whose tokens are divided among ranks.

A rank is one device's copy of a model running a share of a sequence's tokens. Every
layer but attention needs a token alone; attention needs every token's keys and values.
A SequenceExchange gives the ranks of one forward that: each rank passes the queries,
keys and values of its own tokens and gets the attention output for them.

Three exchanges:

- "ulysses": each rank runs whole attention over all tokens for a share of the heads.
  A head is computed as one device computes it, by whatever function is given.
- "gather": each rank keeps its queries and runs the function given over the keys and
  values of all ranks, gathered on its device. A row is computed over the keys one
  device computes it over, in their order.
- "ring": each rank keeps its queries and attends over each rank's keys in turn, then
  joins the parts by the weight each part's keys have in a row. It needs a function
  that also returns that weight.

The ranks of one exchange each call from a thread of their own, with the rank's device
current, and make the same attention calls in the same order. Rank order is token order:
rank 0 holds the first tokens. Ranks may hold different counts of tokens, and the heads
need not divide by the ranks. Tensors a rank passes are on its device, written on the
stream that is current there for the calling thread.

A rank that raises ends the exchange for all: a rank waiting for its peers raises
SequenceExchangeEnded instead of waiting. The exchange holds no tensor between calls.
"""

import math
import threading

import torch

_MISSING = object()

# Scores a reference Ring part holds at once, in FP32 values.
_PART_SCORES = 1 << 26


class SequenceExchangeEnded(RuntimeError):
    """Another rank failed, the ranks disagreed, or the exchange was cancelled."""


def attention_part(q, k, v, scale=None):
    """Attention of q over part of a row's keys, with what Ring needs to join parts.

    q [B, H, Sq, D], k and v [B, H, Sk, D]. Returns the output [B, H, Sq, D], normalized
    over these keys alone, in FP32, and the natural log of the sum of exp of a row's
    scaled scores [B, H, Sq] in FP32. Computed in FP32 from the values given.
    """
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
    keys = k.float().transpose(-1, -2)
    values = v.float()
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    lse = torch.empty(q.shape[:-1], dtype=torch.float32, device=q.device)
    rows = max(1, _PART_SCORES // max(1, q.shape[0] * q.shape[1] * k.shape[2]))
    for start in range(0, q.shape[2], rows):
        scores = torch.matmul(q[:, :, start:start + rows].float() * scale, keys)
        part = torch.logsumexp(scores, dim=-1)
        lse[:, :, start:start + rows] = part
        out[:, :, start:start + rows] = torch.matmul(torch.exp(scores - part.unsqueeze(-1)), values)
    return out, lse


def _shares(count, ranks):
    """The (start, end) of each rank's share of `count`, earlier ranks holding the larger."""
    base, extra = divmod(count, ranks)
    bounds = [0]
    for rank in range(ranks):
        bounds.append(bounds[-1] + base + (1 if rank < extra else 0))
    return list(zip(bounds[:-1], bounds[1:]))


class SequenceExchange:
    """The attention exchange of the ranks of one forward.

    mode: "ulysses", "gather" or "ring".
    partial: for "ring", `partial(q, k, v, scale) -> (out, lse)` as `attention_part`
        returns them; the default is `attention_part`.
    timeout: seconds a rank waits for its peers before it ends the exchange, or None
        to wait until they arrive or the exchange ends.
    """

    def __init__(self, ranks, mode="ulysses", partial=None, timeout=None):
        if ranks < 1:
            raise ValueError("a sequence exchange needs at least one rank")
        if mode not in ("ulysses", "gather", "ring"):
            raise ValueError(f"unknown sequence exchange {mode!r}; expected 'ulysses', 'gather' or 'ring'")
        self.ranks = ranks
        self.mode = mode
        self.partial = attention_part if partial is None else partial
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

        out = self.attention(q, k, v, attend, scale=kwargs.get("scale"))
        if skip_output_reshape:
            return out
        return out.transpose(1, 2).reshape(out.shape[0], out.shape[2], -1)

    def attention(self, q, k, v, attend=None, scale=None):
        """The attention output [B, H, S, D] for this rank's tokens.

        q, k and v are [B, H, S, D] for the S tokens this rank holds. `attend(q, k, v)`
        is the attention one device would run, returning [B, H, S, D]; "ulysses" calls
        it for this rank's heads over the tokens of all ranks, and "gather" for this
        rank's queries over the keys and values of all ranks.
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
                raise ValueError(f"a {exchange.mode} exchange needs the attention function a rank runs")
            if exchange.mode == "ulysses":
                return self._ulysses(call, q, k, v, attend)
            return self._gather(call, q, k, v, attend)
        except SequenceExchangeEnded:
            raise
        except BaseException as error:
            exchange.abort(error)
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
            del parts, q, k, v
            out = attend(*mine)
            del mine
        else:
            del parts
            out = q.new_empty((q.shape[0], 0, sum(counts), q.shape[3]))
        outs = exchange._meet(self.index, (call, "heads"), out)
        del out
        start = sum(counts[:self.index])
        end = start + counts[self.index]
        # All heads, in head order, for this rank's tokens.
        return torch.cat([out[:, :, start:end].to(device) for out in outs], dim=1)

    def _gather(self, call, q, k, v, attend):
        exchange = self.exchange
        device = q.device
        parts = exchange._meet(self.index, (call, "keys"), (k, v))
        self._same_layout(call, [(part[0].shape, part[0].dtype) for part in parts])
        del k, v
        if q.shape[2] == 0:
            return q.new_empty(q.shape)
        # The keys and values of all tokens, in token order.
        keys, values = (torch.cat([part[at].to(device) for part in parts], dim=2) for at in range(2))
        del parts
        return attend(q, keys, values)

    def _ring(self, call, q, k, v, scale):
        exchange = self.exchange
        device = q.device
        parts = exchange._meet(self.index, (call, "keys"), (k, v))
        self._same_layout(call, [(part[0].shape, part[0].dtype) for part in parts])
        del k, v
        if sum(part[0].shape[2] for part in parts) == 0:
            raise ValueError(f"attention call {call}: no rank holds a token")
        out = lse = None
        # Its own keys first, then each peer's in ring order.
        for step in range(exchange.ranks):
            keys, values = parts[(self.index + step) % exchange.ranks]
            if keys.shape[2] == 0 or q.shape[2] == 0:
                continue
            part, weight = exchange.partial(q, keys.to(device), values.to(device), scale)
            del keys, values
            if out is None:
                out, lse = part.float(), weight
                continue
            # A part counts for the share of a row's weight its keys hold.
            total = torch.logaddexp(lse, weight)
            out = out * torch.exp(lse - total).unsqueeze(-1) + part.float() * torch.exp(weight - total).unsqueeze(-1)
            lse = total
        del parts
        if out is None:
            return q.new_empty(q.shape)
        return out.to(q.dtype)
