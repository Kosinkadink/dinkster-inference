# Competing jobs with writable models

Diagnostic for Kosinkadink/comfy-vibe-station#2374. Not for merging.

`competing_jobs.py` runs jobs in separate processes that compete for one CUDA device. Each
owns a writable model and keeps making PyTorch allocations that only fit by taking its own
model's pages, beside a thread that polls memory statistics. It checks that every weight
reads back what was last written, that the page-out callback never runs inside an
allocation, and that the backing file holds everything after unloading. One job is killed
half way and replaced.

```
PYTORCH_ALLOC_CONF=backend:cudaMallocAsync python tools/writeback_stress/competing_jobs.py 600
```

It needs a dinkster-aimdo that has `set_writeback()` and a card no other process uses.
