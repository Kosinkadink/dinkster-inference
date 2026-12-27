"""Installs runtime #22's Governor (the ring streamer and the ledger calls) as it is."""
import os

kept = {}


def install(mm):
    from dinkster_runtime import pytorch_streamer
    from dinkster_runtime.patcher import DinksterBackend

    backend = DinksterBackend(budget_gib=float(os.environ.get("RING_BUDGET_GIB", "6")))
    governor = pytorch_streamer.install_governor(backend)
    governor.set_idle(False)
    kept.update(backend=backend, governor=governor, module=pytorch_streamer)


def report():
    module = kept["module"]
    return {
        "streamers_built": module.STREAMERS_BUILT,
        "streamers": [
            {
                "groups": s.num_groups,
                "group_bytes": sum(s.group_bytes),
                "largest_group": max(s.group_bytes, default=0),
                "mapped_bytes": s.mapped_bytes,
                "overflow_acquires": s.overflow_acquires,
                "rebuilds": s.rebuilds,
                "locked": s.locked,
            }
            for s in module._STREAMERS.values()
        ],
        "backend_peak_bytes": kept["backend"].peak_vmm_bytes,
    }
