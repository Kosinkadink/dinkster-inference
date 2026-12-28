"""Bounded, ordered execution for caller-owned tile decoder replicas."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context


def ordered_tiles(tiles, workers):
    """Decode in parallel with one outstanding tile/result per worker.

    Each callback owns an independent decoder and its execution context: device,
    autograd/inference settings, reservation attachment, loading and transfers.
    Admit all replicas through shared memory reservations before starting work.
    A callback must return on the assembly device, with its device work covered
    by the reservation's stream lifetime. The scheduler neither clones models
    nor changes tile shapes, batching, random streams or blending.
    Consumed results belong to the caller and are outside this queue bound.

    Close this iterator on cancellation. Closing or failure waits for started
    callbacks before returning, so replicas can then be unloaded safely.
    """
    workers = tuple(workers)
    if not workers:
        raise ValueError("Tile execution requires at least one worker")
    if len(workers) == 1:
        for tile in tiles:
            yield workers[0](tile)
        return

    tiles = iter(tiles)
    pending = deque()
    with ThreadPoolExecutor(
        max_workers=len(workers), thread_name_prefix="vae-tile"
    ) as pool:
        try:
            for worker in workers:
                try:
                    tile = next(tiles)
                except StopIteration:
                    break
                pending.append((worker, pool.submit(copy_context().run, worker, tile)))
            while pending:
                worker, future = pending.popleft()
                result = future.result()
                del future
                yield result
                del result
                try:
                    tile = next(tiles)
                except StopIteration:
                    continue
                pending.append((worker, pool.submit(copy_context().run, worker, tile)))
        finally:
            for _, future in pending:
                future.cancel()
