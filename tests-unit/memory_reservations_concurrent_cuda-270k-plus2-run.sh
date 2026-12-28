#!/bin/bash
# The reviewed two-job device script, unmodified, twice: as run, then --streaming, one
# fresh process each, alone on the one visible CUDA device.
#
#   run.sh <python> <tree> <directory for the logs>
#
# EXPECT_TREE, EXPECT_SCRIPT and EXPECT_LIB are the tree's commit and the sha256 of the
# script and of the installed native library. Stops before the first process where any
# of them differs, the tree has changes, the device has under 4 GiB free or another
# process on it; and after a process that does not exit 0, that mapped another native
# library, imported a library module from outside the tree, or did not give the device
# back. A process is ended after 600 s and its log is cut at 16 MiB. Nothing is retried.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$1
TREE=$(cd "$2" && pwd)
LOGS=$3
SCRIPT=$TREE/tests-unit/memory_reservations_concurrent_cuda.py
START=$(date +%s)
mkdir -p "$LOGS" || exit 3
unset PYTHONHOME PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
export PYTHONPATH=$HERE/hook PYTHONDONTWRITEBYTECODE=1

used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
others() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | wc -l; }

LIB=$("$PY" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("dinkster_aimdo.control").origin).resolve().parent / "aimdo.so")')
LIBSHA=$(sha256sum "$LIB" | cut -d' ' -f1)
echo "tree $TREE $(git -C "$TREE" rev-parse HEAD) changed=[$(git -C "$TREE" status --short | tr '\n' ' ')]"
echo "script $(sha256sum "$SCRIPT" | cut -d' ' -f1)"
echo "python $PY $("$PY" -c 'import sys, importlib.metadata as m; print(sys.version.split()[0], "dinkster-aimdo", m.version("dinkster-aimdo"))')"
echo "native $LIB $LIBSHA"
echo "device $(nvidia-smi --query-gpu=uuid,name,memory.used,memory.total --format=csv,noheader) visible=${CUDA_VISIBLE_DEVICES-unset}"
if [ -n "$(git -C "$TREE" status --short)" ] || [ "$(git -C "$TREE" rev-parse HEAD)" != "${EXPECT_TREE:?}" ]; then
    echo "STOP: the tree is not the commit that was reviewed, or has changes"; exit 3
fi
if [ "$(sha256sum "$SCRIPT" | cut -d' ' -f1)" != "${EXPECT_SCRIPT:?}" ] || [ "$LIBSHA" != "${EXPECT_LIB:?}" ]; then
    echo "STOP: the script or the native library is not the one that was to run"; exit 3
fi
if [ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader | wc -l)" != 1 ] && [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "STOP: more than one device and none chosen"; exit 3
fi
BASE=$(used)
if [ "$(others)" != 0 ] || [ "$(free)" -lt 4096 ]; then
    echo "STOP: another process computes on the device, or under 4 GiB of it is free"; exit 3
fi

for way in as-run streaming; do
    flag=; [ "$way" = streaming ] && flag=--streaming
    began=$(date +%s)
    TWO_JOBS_IDENTITY=$LOGS/$way.identity.json timeout 600 "$PY" -u "$SCRIPT" --rounds 12 $flag > >(head -c 16777216 > "$LOGS/$way.log") 2>&1 &
    runner=$!
    mapped=
    while kill -0 "$runner" 2>/dev/null; do
        child=$(pgrep -P "$runner" | head -1)
        if [ -n "$child" ]; then
            now=$(grep -a 'aimdo.*\.so$' "/proc/$child/maps" 2>/dev/null | awk '{print $6}' | sort -u | tr '\n' ' ')
            [ -n "$now" ] && mapped=$now
        fi
        sleep 0.2
    done
    wait "$runner"; code=$?
    sleep 1
    echo "$way: exit $code, $(( $(date +%s) - began )) s, log $(stat -c %s "$LOGS/$way.log") bytes sha256 $(sha256sum "$LOGS/$way.log" | cut -c1-16), device has $(used) MiB in use ($BASE before), mapped [$mapped]"
    echo "$way: $(tr -cd '\11\12\15\40-\176' < "$LOGS/$way.log" | grep -a '^DISTINCT_MODELS_ONE_DEVICE' | tail -1 | cut -c1-1200)"
    "$PY" - "$LOGS/$way.identity.json" "$TREE" "$LIB" <<'PYEOF'
import json, sys
from pathlib import Path
seen, tree, lib = json.load(open(sys.argv[1])), Path(sys.argv[2]), sys.argv[3]
modules = seen.get("modules", {})
ours = [name for name in modules if name.split(".")[0] == "dinkster_inference"]
strays = sorted(name for name in ours if tree not in Path(modules[name]).resolve().parents)
print(f"identity: {len(ours)} dinkster_inference modules, outside the tree {strays}; dinkster_aimdo from {modules.get('dinkster_aimdo.control')}; "
      f"mapped at exit {seen.get('mapped')}; one-job rule in the process {seen.get('one_job_per_aimdo_device')}; alloc conf {seen.get('alloc_conf')}; error {seen.get('error')}")
sys.exit(1 if strays or seen.get("mapped") != [lib] or "error" in seen else 0)
PYEOF
    identity=$?
    if [ "$code" != 0 ]; then
        echo "STOP: $way did not exit 0"; tr -cd '\11\12\15\40-\176' < "$LOGS/$way.log" | tail -25 | cut -c1-600; exit 4
    fi
    if [ "$identity" != 0 ] || { [ -n "$mapped" ] && [ "$mapped" != "$LIB " ]; }; then
        echo "STOP: $way did not run the library or the tree that was to run"; exit 4
    fi
    if [ "$(others)" != 0 ] || [ "$(used)" -gt $(( BASE + 64 )) ]; then
        echo "STOP: the device did not come back to idle after $way"; exit 4
    fi
done
echo "TWO-JOBS-DONE $(du -sk "$LOGS" | cut -f1) KiB of logs, $(( $(date +%s) - START )) s"
