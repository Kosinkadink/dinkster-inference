"""Jobs in separate processes compete for one CUDA device with writable models.

Run on a disposable CUDA host with a dinkster-aimdo that has set_writeback().

Each job owns a writable model in a dynamic patcher. A round does what a prompt does: it
loads the patcher, writes random bytes to some weights, asks PyTorch for about what the
card has free, so most requests only fit by taking the job's own model pages while the
other job holds the rest, gives the memory back, and reads some weights back. Every seventh
round flushes the writes. A second thread in every job polls memory statistics, which keeps
the GIL while it waits for the allocator's mutex.

Every weight must read back exactly what was last written, the page-out callback must never
run inside an allocation, and after unloading the backing file must hold everything.

usage: competing_jobs.py <seconds>
           job A keeps RAM pins and job B saves to its file; B is killed half way, its
           device memory must be gone, and job C takes its place, started again if it finds
           the card too full to get a CUDA context. Exits 0 when A and C do.
           MARGIN=<seconds> is how long a job may overrun before it counts as not returning.
       competing_jobs.py job <name> <seconds> <pin|file> <seed>
           one job. LAYERS=<n> sets its number of weights of about 100 MiB (default 30).
           HOLD=<seconds> is the longest a job keeps its request (default 0.5).
"""
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
TREE = str(Path(__file__).resolve().parents[2])

NO_START = 3

if sys.argv[1] != "job":
    seconds = float(sys.argv[1])

    def start(name, duration, kind, seed):
        return subprocess.Popen([sys.executable, __file__, "job", name, str(duration), kind, str(seed)])

    def device_users():
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout
        return {int(line.split(",")[0]): line.split(",")[1].strip() for line in out.splitlines() if line.strip()}

    a = start("A", seconds, "pin", 1)
    b = start("B", seconds, "file", 2)
    time.sleep(seconds / 2)
    users = device_users()
    print("JOBS before cancel", {name: users.get(job.pid) for name, job in (("A", a), ("B", b))}, flush=True)  # noqa: T201
    b.kill()
    b.wait()
    time.sleep(1)
    assert b.pid not in device_users(), "the killed job still holds device memory"
    c = start("C", seconds / 2 - 5, "file", 3)
    c_end = time.time() + seconds / 2 - 5
    limit = time.time() + seconds / 2 + float(os.environ.get("MARGIN", "180"))

    def finish(job):
        try:
            return job.wait(timeout=max(1, limit - time.time()))
        except subprocess.TimeoutExpired:
            job.kill()
            job.wait()
            return "did not return"

    # Nothing arbitrates the card between processes: a job that finds it full before it has a
    # CUDA context cannot start, and is started again, as a host would.
    restarts = 0
    c_code = finish(c)
    while c_code == NO_START and time.time() < c_end - 20:
        restarts += 1
        c = start("C", c_end - time.time(), "file", 3)
        c_code = finish(c)
    codes = {"A": finish(a), "B (killed)": b.returncode, "C": c_code, "C started again": restarts}
    print("JOBS exit", codes, flush=True)  # noqa: T201
    sys.exit(0 if codes["A"] == 0 and codes["C"] == 0 else 1)

_, _, name, seconds, kind, seed = sys.argv
seconds = float(seconds)
rng = random.Random(int(seed))
sys.path.insert(0, TREE)
started = False


def ended(kind, error, trace):
    if not started and "out of memory" in str(error):
        print("JOB", name, "could not start: the card is full", flush=True)  # noqa: T201
        os._exit(NO_START)
    sys.__excepthook__(kind, error, trace)
    os._exit(1)


sys.excepthook = ended

import torch
import dinkster_aimdo.control as aimdo

assert aimdo.init("cuda") and aimdo.init_device(0)
from dinkster_inference import memory_management, model_management, model_patcher, model_prefetch, ops, utils

memory_management.aimdo_enabled = True
device = torch.device("cuda", 0)
M = 1024 ** 2
G = 1024 * M
LAYERS = int(os.environ.get("LAYERS", "30"))
HOLD = float(os.environ.get("HOLD", "0.5"))

pinned = kind == "pin"
model = torch.nn.ModuleList([ops.WritableWeight((100 * M + 123 * i + 7,), torch.uint8) for i in range(LAYERS)])
model.comfy_writable = True
state, file = utils.create_safetensors(model.state_dict())
model.load_state_dict(state, assign=True)
patcher = model_patcher.ModelPatcherDynamic(model, device, torch.device("cpu"), fast_disk=not pinned)
patcher.load(device)
vbar = patcher._vbar_get()
layers = list(model)
counts = {"rounds": 0, "written": 0, "allocated": 0, "alloc_failed": 0, "took_own_pages": 0, "displaced_layers": 0,
          "read_back": 0, "callbacks": 0, "flushes": 0, "access_failed": 0}
callbacks_inside = 0
inside = False
writeback = ops.WritableWeight.writeback


def counted(layer, value):
    global callbacks_inside
    counts["callbacks"] += 1
    if inside:
        callbacks_inside += 1
    return writeback(layer, value)


ops.WritableWeight.writeback = counted


def write(layer):
    try:
        model_prefetch.pin_modules([layer], device)
        with layer.access(device) as (value, _):
            value.random_(0, 256)
            return value.cpu()
    finally:
        model_prefetch.cleanup_prefetched_modules(None, [layer])


def read(layer):
    try:
        model_prefetch.pin_modules([layer], device)
        with layer.access(device, write=False) as (value, _):
            return value.cpu()
    finally:
        model_prefetch.cleanup_prefetched_modules(None, [layer])


def card_full(error):
    """The other job holds the card: no room for a tensor, a driver object such as a stream, or the cast buffer."""
    return model_management.is_oom(error) or "VRAM grow failed" in str(error)


def in_file(layer):
    found = torch.empty(layer.weight.shape, dtype=layer.weight.dtype)
    assert memory_management.read_tensor_file_slice_into(layer.weight, found)
    return found


def poll():
    while True:
        torch.cuda.memory_allocated(device)


started = True
threading.Thread(target=poll, daemon=True).start()
expected = [torch.zeros(layer.weight.shape, dtype=torch.uint8) for layer in layers]
errors = []
end = time.time() + seconds
while time.time() < end and not errors:
    counts["rounds"] += 1
    patcher.load(device)  # As each prompt does: the model may have its pages again.
    for index in rng.sample(range(LAYERS), 6):
        try:
            expected[index] = write(layers[index])
            counts["written"] += 1
        except RuntimeError as error:
            if not card_full(error):
                raise
            counts["access_failed"] += 1
    loaded = vbar.loaded_size()
    current = sum(layer._v_signature is not None for layer in layers)
    inside = True
    try:
        # About what is free: half the requests fit only by taking this job's own model pages.
        taken = torch.empty([max(G, torch.cuda.mem_get_info(device)[0] + rng.randint(-3 * G // 2, 7 * G // 2))], dtype=torch.uint8, device=device)
        counts["allocated"] += 1
    except RuntimeError as error:
        if not card_full(error):
            raise
        taken = None
        counts["alloc_failed"] += 1
    inside = False
    if vbar.loaded_size() < loaded:
        counts["took_own_pages"] += 1
        counts["displaced_layers"] += current - sum(layer._v_signature is not None for layer in layers)
    time.sleep(rng.uniform(0, HOLD))
    del taken
    torch.cuda.synchronize()
    torch.cuda.empty_cache()  # As between nodes: the pool gives the memory back to the device.
    for index in rng.sample(range(LAYERS), 8):
        try:
            found = read(layers[index])
        except RuntimeError as error:
            if not card_full(error):
                raise
            counts["access_failed"] += 1
            continue
        counts["read_back"] += 1
        if not bool((found == expected[index]).all()):
            errors.append(f"round {counts['rounds']}: layer {index} read back differs")
    if counts["rounds"] % 7 == 0:
        patcher.flush_writes()
        counts["flushes"] += 1

if callbacks_inside:
    errors.append(f"the page-out callback ran inside an allocation {callbacks_inside} times")
patcher.unpatch_model(device_to=torch.device("cpu"))
for index, layer in enumerate(layers):
    if not bool((in_file(layer) == expected[index]).all()):
        errors.append(f"layer {index} differs in the file after unloading")
print("JOB", name, kind, counts, "errors", errors[:5], flush=True)  # noqa: T201
os._exit(1 if errors else 0)
