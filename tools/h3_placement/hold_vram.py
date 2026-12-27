"""A second holder of the card: after --delay seconds takes --gib of device memory in one
allocation, prints what happened and keeps it until it is terminated."""
import argparse
import signal
import sys
import time

import torch

p = argparse.ArgumentParser()
p.add_argument("--gib", type=float, required=True)
p.add_argument("--delay", type=float, default=0.0)
p.add_argument("--tries", type=int, default=1, help="attempts, one a second, before giving up")
a = p.parse_args()
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
torch.cuda.init()
time.sleep(a.delay)
held = None
for attempt in range(a.tries):
    try:
        held = torch.empty(int(a.gib * 2**30), dtype=torch.uint8, device="cuda")
        held.fill_(1)
        break
    except torch.OutOfMemoryError:
        time.sleep(1.0)
free, total = torch.cuda.mem_get_info()
print(f"HOLDER {'holds' if held is not None else 'was refused'} {a.gib} GiB after {a.delay} s and {attempt + 1} tries; "
      f"device free {free / 2**30:.2f} of {total / 2**30:.2f} GiB", flush=True)
while True:
    time.sleep(1.0)
