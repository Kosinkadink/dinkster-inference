#!/bin/bash
# Looks for the wrong output of two jobs that stream on one CUDA device, and has the device
# script trace it: memory_reservations_concurrent_cuda.py --streaming once as it is, then
# with --trace in a fresh process each time until a traced forward differs from its model
# alone, or the given number of traced processes have run. Run alone on the device, from
# the tree this file is in.
#
#   memory_reservations_concurrent_cuda.sh <python> <directory for the logs> [traced processes at most, default 5]
#
# EXPECT_TREE, EXPECT_SCRIPT and EXPECT_LIB are the tree's commit and the sha256 of the
# device script and of the installed native AIMDO library. Nothing runs where one of them
# differs, the tree has changes, another process computes on the device, or under 4 GiB of
# it is free.
#
# A process may exit 0, or 1 with a report of what failed: a wrong output is what this
# looks for. Everything stops after a process that ends any other way, prints no report,
# ran another script, library module or native library than the ones checked, could not
# write its trace, or did not give the device back. A process is ended after 600 s and its
# output is cut at 16 MiB. Nothing is run twice for having failed.
#
# Exit 0: a traced forward differed and its trace is in the log named last. 2: the
# traced processes all ran and none differed. 3: nothing ran. 4: stopped.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TREE=$(cd "$HERE/.." && pwd)
PY=${1:?python} LOGS=${2:?directory for the logs} MOST=${3:-5}
SCRIPT=$HERE/memory_reservations_concurrent_cuda.py
START=$(date +%s)
mkdir -p "$LOGS" || exit 3
unset PYTHONHOME PYTHONPATH PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
export PYTHONDONTWRITEBYTECODE=1

used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
others() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | wc -l; }

LIB=$("$PY" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("dinkster_aimdo.control").origin).resolve().parent / "aimdo.so")') || exit 3
LIBSHA=$(sha256sum "$LIB" | cut -d' ' -f1)
SCRIPTSHA=$(sha256sum "$SCRIPT" | cut -d' ' -f1)
echo "tree $TREE $(git -C "$TREE" rev-parse HEAD) changed=[$(git -C "$TREE" status --short | tr '\n' ' ')]"
echo "script $SCRIPTSHA"
echo "python $PY $("$PY" -c 'import sys, importlib.metadata as m; print(sys.version.split()[0], "dinkster-aimdo", m.version("dinkster-aimdo"))')"
echo "native $LIB $LIBSHA"
echo "device $(nvidia-smi --query-gpu=uuid,name,memory.used,memory.total --format=csv,noheader) visible=${CUDA_VISIBLE_DEVICES-unset}"
if [ -n "$(git -C "$TREE" status --short)" ] || [ "$(git -C "$TREE" rev-parse HEAD)" != "${EXPECT_TREE:?}" ]; then
    echo "STOP: the tree is not the commit that was to run, or has changes"; exit 3
fi
if [ "$SCRIPTSHA" != "${EXPECT_SCRIPT:?}" ] || [ "$LIBSHA" != "${EXPECT_LIB:?}" ]; then
    echo "STOP: the script or the native library is not the one that was to run"; exit 3
fi
if [ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader | wc -l)" != 1 ] && [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "STOP: more than one device and none chosen"; exit 3
fi
BASE=$(used)
if [ "$(others)" != 0 ] || [ "$(free)" -lt 4096 ]; then
    echo "STOP: another process computes on the device, or under 4 GiB of it is free"; exit 3
fi

# One process: its output to a log, then what the log says. Returns 0 where the process ran
# what was checked and nothing differed, 10 where a forward differed, 4 where all stops.
one() {
    name=$1; shift
    began=$(date +%s)
    timeout 600 "$PY" -u "$SCRIPT" --rounds 12 --streaming "$@" 2>&1 | head -c 16777216 > "$LOGS/$name.txt"
    code=${PIPESTATUS[0]}
    sleep 1
    echo "$name: exit $code, $(( $(date +%s) - began )) s, log $LOGS/$name.txt $(stat -c %s "$LOGS/$name.txt") bytes sha256 $(sha256sum "$LOGS/$name.txt" | cut -d' ' -f1), device has $(used) MiB in use ($BASE before)"
    "$PY" - "$LOGS/$name.txt" "$SCRIPTSHA" "$LIB" "$LIBSHA" "$name" "$@" <<'PYEOF'
import json, sys
log, script, lib, libsha, name, *flags = sys.argv[1:]
lines = open(log, errors="replace").read().splitlines()
last = max((index for index, line in enumerate(lines) if line.startswith("DISTINCT_MODELS_ONE_DEVICE_")), default=None)
first = next((index for index, line in enumerate(lines) if line == "{"), None)
if last is None or first is None or first > last:
    print(f"{name}: no report in the log")
    sys.exit(4)
print(f"{name}: {lines[last][:600]}")
try:
    report = json.loads("\n".join(lines[first:last]))
except ValueError as error:
    print(f"{name}: the report cannot be read: {error}")
    sys.exit(4)
identity, overlap, trace = report.get("identity", {}), report.get("overlap", {}), report.get("trace")
ran = identity.get("script_sha256") == script and identity.get("library_modules_outside_this_tree") == [] and identity.get("native_libraries") == {lib: libsha}
print(f"{name}: ran what was checked: {ran}; traced: {report.get('traced')}; allocator {report.get('allocator')}")
differing = overlap.get("forwards_that_differ_from_the_model_alone")
print(f"{name}: forwards that differ {json.dumps(differing)}; errors the jobs ended by {overlap.get('errors_the_jobs_ended_by')}")
print(f"{name}: streamed {overlap.get('weights_given_none_and_streamed')}, asked for scratch {overlap.get('layers_that_asked_for_a_streams_scratch')}, "
      f"found it held {overlap.get('of_them_found_it_held')}, scratch grown {overlap.get('scratch_grown_mib')} MiB, "
      f"rounds begun inside the other job's {overlap.get('rounds_begun_inside_a_round_of_the_other_job')}")
if trace is not None:
    print(f"{name}: trace records {trace.get('records')}, errors {trace.get('errors')}, memory written again {json.dumps(trace.get('memory_written_again', {}).get('between_jobs'))} between jobs")
    for wrong in trace.get("wrong", []):
        print(f"{name}: {wrong.get('job')} round {wrong.get('round')}: layers that differ {wrong.get('layers_that_differ')}, "
              f"copied to {[each.get('to') for each in wrong.get('its_weight_was_copied', [])]}, "
              f"written there before it had computed by {[each.get('by') for each in wrong.get('written_there_before_it_had_computed', [])]}, "
              f"computed with {json.dumps(wrong.get('computed_with'))}")
if not ran or ("--trace" in flags) != bool(report.get("traced")) or (trace is not None and trace.get("errors")) or differing is None:
    sys.exit(4)
sys.exit(10 if any(differing) else 0)
PYEOF
    told=$?
    if [ "$code" != 0 ] && [ "$code" != 1 ]; then
        echo "STOP: $name ended with $code"; tr -cd '\11\12\15\40-\176' < "$LOGS/$name.txt" | tail -25 | cut -c1-600; return 4
    fi
    if [ "$told" != 0 ] && [ "$told" != 10 ]; then
        echo "STOP: $name did not run what was checked, or its report or trace is not whole"; tr -cd '\11\12\15\40-\176' < "$LOGS/$name.txt" | tail -25 | cut -c1-600; return 4
    fi
    if [ "$(others)" != 0 ] || [ "$(used)" -gt $(( BASE + 64 )) ]; then
        echo "STOP: the device did not come back to idle after $name"; return 4
    fi
    return "$told"
}

one as-it-is
[ $? = 4 ] && exit 4
for (( number = 1; number <= MOST; number++ )); do
    one "traced-$number" --trace
    case $? in
        10) echo "TRACED-A-WRONG-OUTPUT traced-$number, $(( $(date +%s) - START )) s"; exit 0 ;;
        4) exit 4 ;;
    esac
done
echo "NO-TRACED-RUN-DIFFERED $MOST traced processes, $(( $(date +%s) - START )) s"
exit 2
