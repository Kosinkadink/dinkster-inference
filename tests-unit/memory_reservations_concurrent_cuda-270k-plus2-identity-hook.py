"""Writes, as the process ends, where its library modules and its native Aimdo library
came from. It imports nothing and changes nothing; it only reads what was loaded."""
import atexit
import json
import os
import sys


def _identity():
    path = os.environ.get("TWO_JOBS_IDENTITY")
    try:
        found = {}
        for name, module in list(sys.modules.items()):
            top = name.split(".")[0]
            if top in ("dinkster_inference", "dinkster_aimdo") or name == "torch":
                where = getattr(module, "__file__", None)
                if where:
                    found[name] = where
        mapped = sorted({line.split()[-1] for line in open("/proc/self/maps") if line.rstrip().endswith(".so") and "aimdo" in line})
        reservations = sys.modules.get("dinkster_inference.memory_reservations")
        seen = {"argv": sys.argv, "executable": sys.executable, "modules": found, "mapped": mapped,
                "one_job_per_aimdo_device": getattr(reservations, "ONE_JOB_PER_AIMDO_DEVICE", None),
                "alloc_conf": os.environ.get("PYTORCH_ALLOC_CONF"), "pythonpath": os.environ.get("PYTHONPATH")}
    except Exception as error:  # Never the process's problem.
        seen = {"error": repr(error)}
    with open(path, "w") as out:
        json.dump(seen, out, sort_keys=True)


if os.environ.get("TWO_JOBS_IDENTITY"):
    atexit.register(_identity)
