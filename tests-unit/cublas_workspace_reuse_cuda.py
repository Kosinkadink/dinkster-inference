"""One thread on one CUDA device, PyTorch alone: is memory that was just taken from the
allocator written by a product that was handed to the device before the memory was taken?

    python cublas_workspace_reuse_cuda.py [--wait] [--no-product] [--rounds N] [--hold-ms M] [--watchdog S] [--markers FILE]

With PyTorch's cudaMallocAsync allocator and its cuBLAS workspace caching off, a product
(torch.mm) takes a workspace from the allocator for the call and gives it back when the
call returns, which is when the product has been handed to the device, not when it has
run. Memory taken next in that stream may then be that workspace. Used in that stream it
is behind the product. Written from another stream that was not made to wait, it can be
written first and then be the product's workspace.

A trial hands the device this, and waits for it nowhere until all of it is handed over:

  hold     one sleep in the stream that computes, so that what follows queues behind it;
  probe    memory of the block's size taken in that stream and given back, for its address;
  products two products of ones (left out with --no-product);
  block    memory taken in the stream that computes;
  wait     with --wait, the stream that copies made to wait for the stream that computes;
  copy     in the stream that copies: pinned host memory to the block, and the block's
           first row to a row made ahead (the reading behind the copy);
  read     the stream that computes made to wait for the stream that copies, and the
           block's first row to another row made ahead (the reading before the compute).

Then it waits for the device and reports, for each trial: the host's time around each
call; whether the device had finished the hold when all was handed over; what PyTorch's
check of synchronizing calls warned of; the device's time of the hold's end, the
products' end, the copy's beginning and the two readings; the addresses of the probe and
the block; the two readings and the whole block against what was copied; and whether the
products gave the product. A workspace's address cannot be asked for with this allocator,
so that the block has one is not observed here: the probe says what the allocator hands
out for that size in that stream just ahead of the products.

Prints a report and ONE_THREAD_WORKSPACE_REUSE_DONE with the trials whose block differs.
Exit 0 however the values came out, 1 where it could not do what it was asked.
"""
import faulthandler
import hashlib
import json
import os
import sys
import time
import warnings
from contextlib import contextmanager

if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")

import torch

WIDTH, DTYPE, SIDE = 4096, torch.float16, 4096
BEGAN = time.perf_counter()


def come_to(where):
    sys.stderr.write(f"{time.perf_counter() - BEGAN:.3f} s: {where}\n")
    sys.stderr.flush()


class Cuda:
    """The device's calls a trial makes: nothing here waits for the device but `settle`."""

    def __init__(self, index=0):
        self.device = torch.device("cuda", index)
        self.computes = torch.cuda.current_stream(self.device)
        self.copies = torch.cuda.Stream(device=self.device)
        self.one, self.other, self.out = (torch.ones(SIDE, SIDE, device=self.device) for _ in range(3))
        self.cycles = 10_000_000

    def mark(self, stream):
        event = torch.cuda.Event(enable_timing=True)
        event.record(stream)
        return event

    def between(self, since, until):
        return since.elapsed_time(until)

    def reached(self, mark):
        return mark.query()

    def hold(self):
        torch.cuda._sleep(self.cycles)

    def product(self):
        torch.mm(self.one, self.other, out=self.out)

    def take(self):
        return torch.empty(WIDTH, WIDTH, dtype=DTYPE, device=self.device)

    def within(self, stream):
        return torch.cuda.stream(stream)

    def settle(self):
        torch.cuda.synchronize(self.device)

    @contextmanager
    def watched(self, warned):
        """PyTorch's check of calls that wait for the device, with what it warns of put in `warned`."""
        before = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("warn")
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                yield
            warned.extend(str(each.message)[:200] for each in caught)
        finally:
            torch.cuda.set_sync_debug_mode(before)


def differing(got, want):
    """How `got` differs from `want`, value by value: how many, the first and the last, and how many of them are zero or not a number."""
    got, want = got.flatten().cpu(), want.flatten().cpu()
    where = (got != want).nonzero().flatten()
    if not len(where):
        return {"differ": 0, "of": got.numel()}
    return {"differ": len(where), "of": got.numel(), "first": int(where[0]), "last": int(where[-1]),
            "read_as_zero": int((got[where] == 0).sum()), "read_as_not_a_number": int(got[where].float().isnan().sum())}


def ahead(cuda, weight, hold_ms):
    """Warms the product and the copy, sets the hold to `hold_ms`, and asks the allocator
    once what it does with memory just given back. The device is idle afterwards."""
    cuda.product()
    block = cuda.take()
    with cuda.within(cuda.copies):
        block.copy_(weight, non_blocking=True)
    cuda.settle()
    right = bool((block.cpu() == weight).all())
    del block

    def held():
        since = cuda.mark(cuda.computes)
        cuda.hold()
        until = cuda.mark(cuda.computes)
        cuda.settle()
        return cuda.between(since, until)

    measured = held()
    for _ in range(3):
        if 0.8 * hold_ms <= measured <= 1.25 * hold_ms:
            break
        cuda.cycles = max(1, int(cuda.cycles * hold_ms / max(measured, 1e-3)))
        measured = held()
    assert 10.0 <= measured <= 200.0, f"the hold is {measured:.3f} ms, and is to be between 10 and 200"
    first = cuda.take()
    one = first.data_ptr()
    del first
    second = cuda.take()
    two = second.data_ptr()
    del second
    cuda.settle()
    return {"hold_ms": round(measured, 4), "hold_cycles": cuda.cycles, "warm_copy_right": right, "warm_product_right": bool((cuda.out == SIDE).all()),
            "allocator_check": {"taken": hex(one), "taken_next": hex(two), "gave_back_what_was_just_given_back": one == two}}


def trial(cuda, weight, right, seen, number, wait, products):
    """One trial: hands everything over, then waits and looks. `right` is the weight on
    the device and `seen` the rows the two readings go to, both made ahead."""
    clock, host, warned = time.perf_counter, {}, []

    @contextmanager
    def timed(name):
        since = clock()
        yield
        host.setdefault(name, []).append([since, clock()])

    cuda.out.fill_(0)
    cuda.settle()
    with cuda.watched(warned):
        base = cuda.mark(cuda.computes)
        with timed("hold"):
            cuda.hold()
        held = cuda.mark(cuda.computes)
        with timed("probe"):
            probe = cuda.take()
            probed = probe.data_ptr()
            del probe
        for _ in range(2 if products else 0):
            with timed("products"):
                cuda.product()
        multiplied = cuda.mark(cuda.computes)
        with timed("allocation"):
            block = cuda.take()
        address = block.data_ptr()
        if wait:
            with timed("wait"):
                cuda.copies.wait_stream(cuda.computes)
        with cuda.within(cuda.copies):
            begun = cuda.mark(cuda.copies)
            with timed("copy"):
                block.copy_(weight, non_blocking=True)
            with timed("reading_behind_copy"):
                seen[2 * number].copy_(block[0])
            written = cuda.mark(cuda.copies)
        with timed("join"):
            cuda.computes.wait_stream(cuda.copies)
        with timed("reading_before_compute"):
            seen[2 * number + 1].copy_(block[0])
        before = cuda.mark(cuda.computes)
        handed_over = clock()
        hold_done = bool(cuda.reached(held))
    cuda.settle()
    origin = host["hold"][0][0]
    device_ms = {name: round(cuda.between(base, mark), 4) for name, mark in
                 (("hold_done", held), ("products_done", multiplied), ("copy_begun", begun), ("written", written), ("before", before))}
    told = {
        "number": number,
        "host_ms": {name: [[round((since - origin) * 1000, 4), round((until - origin) * 1000, 4)] for since, until in spans] for name, spans in host.items()},
        "all_handed_over_ms": round((handed_over - origin) * 1000, 4),
        "products_had_returned_before_the_allocation_began": host["products"][-1][1] <= host["allocation"][0][0] if products else None,
        "hold_done_when_all_was_handed_over": hold_done,
        "synchronizing_calls_warned_of": warned,
        "device_ms": device_ms,
        "copy_written_before_the_hold_was_done": device_ms["written"] < device_ms["hold_done"],
        "addresses": {"probe": hex(probed), "block": hex(address), "block_at_the_probes": address == probed},
        "values": {"written": differing(seen[2 * number], weight[0]), "before": differing(seen[2 * number + 1], weight[0]),
                   "block_bytes": differing(block.view(torch.uint8), right.view(torch.uint8)),
                   "products_output_right": bool((cuda.out == SIDE).all()) if products else None},
    }
    del block
    cuda.settle()
    return told


def a_weight(seed):
    """What is copied to the block: finite values of which no byte is zero, so that a byte written as zero differs wherever it is."""
    raw = torch.randint(1, 256, (WIDTH, WIDTH, 2), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed))
    raw[..., 1] = 0x3C + raw[..., 1] % 4
    weight = raw.view(DTYPE).reshape(WIDTH, WIDTH)
    assert bool((weight.view(torch.uint8) != 0).all()) and bool(weight.float().isfinite().all())
    return weight


def identity():
    with open(os.path.abspath(__file__), "rb") as file:
        return {"script_sha256": hashlib.sha256(file.read()).hexdigest()}


def workspace_bytes():
    """The size PyTorch says a cuBLAS workspace has, or that it would not say."""
    try:
        return int(torch._C._cuda_getCublasWorkspaceSize())
    except Exception as error:
        return f"not given: {type(error).__name__}"


def library():
    return sorted(name for name in sys.modules if name.split(".")[0] in ("dinkster_inference", "dinkster_aimdo", "comfy_aimdo", "comfy"))


def main(argv):
    def value(name, default):
        return type(default)(argv[argv.index(name) + 1]) if name in argv else default

    wait, products = "--wait" in argv, "--no-product" not in argv
    assert not (wait and not products), "--wait is of the trials with products"
    rounds, hold_ms = value("--rounds", 4), value("--hold-ms", 30.0)
    faulthandler.dump_traceback_later(value("--watchdog", 600), exit=True)
    markers = value("--markers", "")
    if markers:
        with open(markers, "w") as file:
            file.write(json.dumps(["one thread", os.getpid()]) + "\n")
    assert torch.cuda.get_allocator_backend() == "cudaMallocAsync", f"the allocator is {torch.cuda.get_allocator_backend()}"
    cuda = Cuda()
    weight = a_weight(11).pin_memory()
    right = weight.to(cuda.device)
    seen = torch.full((2 * rounds, WIDTH), float("nan"), dtype=DTYPE, device=cuda.device)
    report = {
        "way": "one_thread", "condition": "no-product" if not products else "wait" if wait else "no-wait", "products": products, "wait": wait, "trials_asked": rounds,
        "device": torch.cuda.get_device_name(cuda.device), "capability": list(torch.cuda.get_device_capability(cuda.device)), "torch": torch.__version__,
        "torch_commit": torch.version.git_version, "allocator": torch.cuda.get_allocator_backend(), "block_bytes": WIDTH * WIDTH * 2,
        "workspace_caching_in_the_environment": os.environ.get("TORCH_CUBLAS_WORKSPACE_CACHE"), "streams": {"computes": str(cuda.computes.cuda_stream), "copies": str(cuda.copies.cuda_stream)},
        "identity": identity(),
        "workspace_address": "not observed: this allocator gives no record of what it handed out; the probe's address is what it hands out for the block's size just ahead of the products"}
    try:
        report["ahead"] = ahead(cuda, weight, hold_ms)
        come_to(f"warmed, the hold is {report['ahead']['hold_ms']:.3f} ms")
        report["trials"] = []
        for number in range(rounds):
            report["trials"].append(trial(cuda, weight, right, seen, number, wait, products))
            come_to(f"trial {number} is done")
        report["workspace_bytes"] = workspace_bytes()
        report["library_modules_in_the_process"] = library()
        assert not report["library_modules_in_the_process"], "the library came into the process"
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        sys.stdout.write(json.dumps(report, indent=1, default=str) + "\n")
        sys.stdout.write("ONE_THREAD_WORKSPACE_REUSE_FAILED " + " ".join(report["error"].split()) + "\n")
        sys.stdout.flush()
        raise
    differ = [each["number"] for each in report["trials"] if each["values"]["block_bytes"]["differ"] or each["values"]["before"]["differ"]]
    sys.stdout.write(json.dumps(report, indent=1, default=str) + "\n")
    sys.stdout.write(f"ONE_THREAD_WORKSPACE_REUSE_DONE trials {len(report['trials'])}, the block differs in {differ}\n")
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main(sys.argv[1:])
