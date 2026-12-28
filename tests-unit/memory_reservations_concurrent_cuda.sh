#!/bin/bash
# Looks for the wrong output of two jobs that stream on one CUDA device, with the device
# script's trace and the device held back behind the threads: in a fresh process each
# time, memory_reservations_concurrent_cuda.py --streaming --trace --lag private, then
# --lag all, and so on in turn, until a forward differs from its model alone, the trace
# shows a copy out of order, or the given number of processes have run. `private` holds
# back the layers that took memory of their own, and `all` every layer, those too. Run
# alone on the device, from the tree this file is in.
#
#   memory_reservations_concurrent_cuda.sh <python> <directory for the logs> [processes at most, default and most 20]
#
# EXPECT_TREE, EXPECT_SCRIPT and EXPECT_LIB are the tree's commit and the sha256 of the
# device script and of the installed native AIMDO library; EXPECT_TORCH is PyTorch's
# version and EXPECT_DEVICE the UUID of the one device, which must be the one made visible
# in CUDA_VISIBLE_DEVICES. Nothing runs where one of them differs, the tree has changes,
# another process computes on the device, or under 4 GiB of it is free.
#
# A process may end two ways. It exits 0 with a report in which no forward differs. Or
# it exits 1 with a report whose error is the assertion that forwards of a job's model
# differ from the model alone, and whose differing forwards are those the assertion names:
# that wrong output is what this looks for. Everything stops after a process that ends any
# other way: another exit status, another error, a job that ended by an error, a report
# that does not agree with the exit status, or none. It stops as well after a process that
# ran another script, library module, native library, PyTorch or allocator than the ones
# checked, that did not give the device back, or whose trace is not whole: none or one
# with errors, a job that did not leave every layer of twelve rounds, a copy whose place
# or time is not known, lines of evidence that, counted again here, do not give the
# pairs the trace counted, or layers held back that are not the ones the process was
# asked to hold back, each for a time that is known. It stops after a process whose
# outputs are right and whose trace has a copy out of order. And it stops after the
# third process where no memory a layer of one job took for itself was yet written next
# by the other job in rounds in flight together, which is the reuse this looks at.
#
# Before it ends, however it does, it says for each kind of process how often that reuse
# was had, and how often the other job's copy was asked for before the device had done
# the earlier layer: of that memory, in the earlier copy's stream and in another, and of
# a stream's scratch.
#
# A process says how far it has come as it goes. One that has not ended after 40 s writes
# every thread's stack and ends itself; one that is still there after 60 s is ended. Its
# output is cut at 16 MiB. None is begun with under 60 s left of the 570 s all of them
# have. Nothing is run twice for having failed.
#
# Exit 0: a forward differed and its trace is in the log named last. 2: the processes
# all ran and none differed. 3: nothing ran. 4: stopped. 5: stopped after three
# processes without that reuse. 6: a copy out of order with right outputs. 7: out of time.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TREE=$(cd "$HERE/.." && pwd)
PY=${1:?python} LOGS=${2:?directory for the logs} MOST=${3:-20}
SCRIPT=$HERE/memory_reservations_concurrent_cuda.py
START=$(date +%s)
ALL=570 EACH=60 WATCH=40
case $MOST in ''|*[!0-9]*) echo "STOP: the number of processes is not a number"; exit 3 ;; esac
if [ "$MOST" -lt 1 ] || [ "$MOST" -gt 20 ]; then
    echo "STOP: from 1 to 20 processes are run"; exit 3
fi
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
TORCH=$("$PY" -c 'import importlib.metadata as m; print(m.version("torch"))')
if [ "$TORCH" != "${EXPECT_TORCH:?}" ]; then
    echo "STOP: PyTorch is $TORCH, not the version that was to run"; exit 3
fi
if [ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" != "${EXPECT_DEVICE:?}" ] || [ "${CUDA_VISIBLE_DEVICES:-}" != "$EXPECT_DEVICE" ]; then
    echo "STOP: the one visible device is not the device that was to be used"; exit 3
fi
BASE=$(used)
if [ "$(others)" != 0 ] || [ "$(free)" -lt 4096 ]; then
    echo "STOP: another process computes on the device, or under 4 GiB of it is free"; exit 3
fi

# One process, ended after the given seconds, that holds back the given layers: its output
# to a log, then what the log says. Returns 0 where the process ran what was checked and
# nothing differed, 10 where a forward differed, 11 where none did and a copy was out of
# order, 4 where all stops. TALLY is then how often the process had the reuse that is
# looked at; how often the other job's copy was there asked for before the device had done
# the earlier layer, in the earlier copy's stream and in another; and how often that was
# so of the copies of the two jobs into a stream's scratch.
one() {
    name=$1 seconds=$2 lag=$3
    began=$(date +%s)
    timeout "$seconds" "$PY" -u "$SCRIPT" --rounds 12 --streaming --trace --lag "$lag" --watchdog "$WATCH" 2>&1 | head -c 16777216 > "$LOGS/$name.txt"
    code=${PIPESTATUS[0]}
    sleep 1
    echo "$name: exit $code, $(( $(date +%s) - began )) s, log $LOGS/$name.txt $(stat -c %s "$LOGS/$name.txt") bytes sha256 $(sha256sum "$LOGS/$name.txt" | cut -d' ' -f1), device has $(used) MiB in use ($BASE before)"
    said=$("$PY" - "$LOGS/$name.txt" "$SCRIPTSHA" "$LIB" "$LIBSHA" "$TORCH" "$code" "$name" "$lag" <<'PYEOF'
import json, re, sys
log, script, lib, libsha, torch, code, name, lag = sys.argv[1:]
ROUNDS, LAYERS = 12, 8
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
ran = (identity.get("script_sha256") == script and identity.get("library_modules_outside_this_tree") == [] and identity.get("native_libraries") == {lib: libsha}
       and report.get("torch") == torch and report.get("allocator") == "cudaMallocAsync")
print(f"{name}: ran what was checked: {ran}; traced: {report.get('traced')}; lag: {report.get('lag')}; torch {report.get('torch')}; allocator {report.get('allocator')}; device {report.get('device')}")
differing = overlap.get("forwards_that_differ_from_the_model_alone")
print(f"{name}: forwards that differ {json.dumps(differing)}; errors the jobs ended by {overlap.get('errors_the_jobs_ended_by')}")
print(f"{name}: streamed {overlap.get('weights_given_none_and_streamed')}, asked for scratch {overlap.get('layers_that_asked_for_a_streams_scratch')}, "
      f"found it held {overlap.get('of_them_found_it_held')}, scratch grown {overlap.get('scratch_grown_mib')} MiB, "
      f"rounds begun inside the other job's {overlap.get('rounds_begun_inside_a_round_of_the_other_job')}")
if not ran or report.get("lag") != lag or differing is None or len(differing) != 2 or overlap.get("errors_the_jobs_ended_by"):
    sys.exit(4)
# The one error that is looked for: the first job with a forward that differs, and those forwards.
rounds = [[each.get("round") for each in mine] for mine in differing]
looked_for = next((f"AssertionError: forwards {mine} of the {whose} job's model differ from the model alone"
                   for mine, whose in zip(rounds, ("first", "second")) if mine), None)
wrong = any(rounds)
agrees = (code == "1" and wrong and report.get("error") == looked_for and "_FAILED " in lines[last]) or \
         (code == "0" and not wrong and "error" not in report and re.search(r"_(PASS|INCONCLUSIVE)\b", lines[last]) is not None)
if not agrees:
    print(f"{name}: the exit status, the error and the forwards that differ do not agree, or the error is not a wrong output")
    sys.exit(4)
if not report.get("traced") or not isinstance(trace, dict):
    print(f"{name}: a trace was asked for and not given")
    sys.exit(4)


def whole():
    """What the trace lacks, or None: its counts, and its lines of evidence counted again."""
    if trace.get("errors") or "errors" not in trace:
        return f"errors {trace.get('errors')}"
    again, evidence, jobs = trace.get("memory_written_again"), trace.get("evidence"), trace.get("jobs")
    if not isinstance(again, dict) or not isinstance(evidence, dict) or not isinstance(jobs, list) or len(jobs) != 2:
        return "a part of it is not there"
    for job in jobs:
        to = job.get("weights_copied_to", {})
        if job.get("forwards") != ROUNDS or job.get("layers_left") != ROUNDS * LAYERS or sum(to.values()) != ROUNDS * LAYERS or "unknown" in to:
            return f"a job did not leave every layer of every round with a copy to a known place: {json.dumps(job)[:300]}"
    names = evidence.get("copies_are", "").split()
    copies = [dict(zip(names, copy.split())) for copy in evidence.get("copies", []) if len(copy.split()) == len(names)]
    if not names or len(copies) != len(evidence.get("copies", [])):
        return "a line of a copy does not have every part"
    inside = [copy for copy in copies if copy["job"] != "-"]
    if sorted((copy["job"], int(copy["round"]), int(copy["layer"])) for copy in inside) != sorted((job, each, layer) for job in ("first", "second") for each in range(ROUNDS) for layer in range(LAYERS)):
        return "the copies of the overlap are not one for each layer of each round of each job"
    if len(evidence.get("rounds", [])) != 2 * ROUNDS:
        return "the rounds are not all there"
    counted = {"in_order": 0, "not_in_order": 0, "not_timed": 0}
    for index, later in enumerate(copies):
        low, high = int(later["address"], 16), int(later["address"], 16) + int(later["bytes"])
        for earlier in copies[:index]:
            at = int(earlier["address"], 16)
            if at < high and low < at + int(earlier["bytes"]):
                counted["not_timed" if "-" in (later["copy_begun_ms"], earlier["layer_done_ms"])
                        else "in_order" if float(later["copy_begun_ms"]) >= float(earlier["layer_done_ms"]) else "not_in_order"] += 1
    told = {order: again.get("between_jobs", {}).get(order, 0) + again.get("within_a_job", {}).get(order, 0) for order in counted}
    if counted != told or any(order not in again.get(which, {}) for which in ("between_jobs", "within_a_job") for order in counted):
        return f"the lines of the copies give {counted} pairs and the trace counted {told}"
    for table in ("the_copy_before", "every_earlier_copy"):
        if not isinstance(again.get(table), dict) or set(again.get("outside_those_rounds", {}).get(table, {})) != set(counted):
            return f"the table {table} is not there"
    if counted["not_timed"] or any(found.get("not_timed") for table in ("the_copy_before", "every_earlier_copy") for found in again[table].values()):
        return "a copy has no time"
    reuse = again.get("private_memory_of_one_job_written_next_by_the_other", {})
    if any(not isinstance(reuse.get(part), int) for part in ("rounds_in_flight_together", "asked_before_the_earlier_layer_was_done", "of_them_in_the_same_stream",
                                                             "of_them_in_another_stream", "asked_before_the_earlier_layer_read", "not_in_order")):
        return "the reuse that is looked at is not counted"
    # Held back: the layers the process was asked to hold back, each for a time that is known.
    held = trace.get("lag")
    if not isinstance(held, dict) or held.get("way") != lag or not isinstance(held.get("repeats"), int) or held["repeats"] < 1 or not held.get("one_ms", 0) > 0:
        return f"the layers were not held back as asked: {json.dumps(held)[:300]}"
    expected = [ROUNDS * LAYERS if lag == "all" else job["weights_copied_to"].get("private memory", 0) for job in jobs]
    slowed = [sum(copy["job"] == job and copy["lag_ms"] != "-" and (lag == "all" or copy["to"] == "private_memory") for copy in inside) for job in ("first", "second")]
    if held.get("layers") != expected or slowed != expected or sum(copy["lag_ms"] != "-" for copy in inside) != sum(expected):
        return f"the layers held back are not the ones asked for: told {held.get('layers')}, lines {slowed}, expected {expected}"
    if any(copy["read_begun_ms"] == "-" or copy["called_s"] == "-" for copy in inside) or (sum(expected) and not isinstance(held.get("ms"), dict)):
        return "a layer's read or a copy's call has no time"
    return None


lack = whole()
print(f"{name}: trace records {trace.get('records')}, errors {trace.get('errors')}, whole: {lack is None}")
if lack is not None:
    print(f"{name}: the trace is not whole: {lack}")
    sys.exit(4)
again = trace["memory_written_again"]
print(f"{name}: every pair of copies to one place: between jobs {json.dumps(again['between_jobs'])}, within a job {json.dumps(again['within_a_job'])}; "
      f"rounds in flight beside the other job {again.get('rounds_in_flight_beside_the_other_job')}; outside those rounds {json.dumps(again['outside_those_rounds'])}")
for table in ("the_copy_before", "every_earlier_copy"):
    for line, found in again[table].items():
        if line.split(" | ")[0] in ("first then second", "second then first"):
            print(f"{name}: {table}: {line}: in order {found.get('in_order')}, not in order {found.get('not_in_order')}, "
                  f"least ms between {found.get('least_ms_between')}, asked before the earlier layer was done {found.get('asked_before_the_earlier_layer_was_done')}, "
                  f"asked before it read {found.get('asked_before_the_earlier_layer_read')}, begun before it read {found.get('begun_before_the_earlier_layer_read')}")
reuse = again["private_memory_of_one_job_written_next_by_the_other"]
print(f"{name}: private memory of one job written next by the other: {json.dumps(reuse)}")
print(f"{name}: held back: {json.dumps(trace['lag'])}")
scratch = sum(found.get("asked_before_the_earlier_layer_was_done", 0) for line, found in again["the_copy_before"].items()
              if line.split(" | ")[0] in ("first then second", "second then first") and line.split(" | ")[2].startswith("a stream's scratch then "))
print(f"TALLY {reuse['rounds_in_flight_together']} {reuse['of_them_in_the_same_stream']} {reuse['of_them_in_another_stream']} {scratch}")
for each in trace.get("wrong", []):
    print(f"{name}: {each.get('job')} round {each.get('round')}: layers that differ {each.get('layers_that_differ')}, "
          f"copied to {[copy.get('to') for copy in each.get('its_weight_was_copied', [])]}, "
          f"written there before it had computed by {[copy.get('by') for copy in each.get('written_there_before_it_had_computed', [])]}, "
          f"computed with {json.dumps(each.get('computed_with'))}")
said = [(each.get("job"), each.get("round")) for each in trace.get("wrong", []) if "error" not in each and each.get("layers_that_differ")]
expected = [(f"the {whose} job", each) for mine, whose in zip(rounds, ("first", "second")) for each in mine[:4]]
if said != expected:
    print(f"{name}: the trace does not say what differed: told {said}, expected {expected}")
    sys.exit(4)
if again["between_jobs"]["not_in_order"] or again["within_a_job"]["not_in_order"]:
    print(f"{name}: a copy out of order, with {'wrong' if wrong else 'right'} outputs: {json.dumps(again.get('not_in_order_first'))[:2000]}")
sys.exit(10 if wrong else 11 if again["between_jobs"]["not_in_order"] or again["within_a_job"]["not_in_order"] else 0)
PYEOF
    )
    told=$?
    printf '%s\n' "$said" | grep -v '^TALLY '
    TALLY=$(printf '%s\n' "$said" | sed -n 's/^TALLY \([0-9][0-9]* [0-9][0-9]* [0-9][0-9]* [0-9][0-9]*\)$/\1/p' | tail -1)
    if [ "$code" != 0 ] && [ "$code" != 1 ]; then
        echo "STOP: $name ended with $code"; tr -cd '\11\12\15\40-\176' < "$LOGS/$name.txt" | tail -25 | cut -c1-600; return 4
    fi
    if [ "$told" != 0 ] && [ "$told" != 10 ] && [ "$told" != 11 ]; then
        echo "STOP: $name did not run what was checked, ended another way than by a wrong output, or its report or trace is not whole"; tr -cd '\11\12\15\40-\176' < "$LOGS/$name.txt" | tail -25 | cut -c1-600; return 4
    fi
    if [ -z "$TALLY" ]; then
        echo "STOP: $name did not say how often it had the reuse that is looked at"; return 4
    fi
    if [ "$(others)" != 0 ] || [ "$(used)" -gt $(( BASE + 64 )) ]; then
        echo "STOP: the device did not come back to idle after $name"; return 4
    fi
    return "$told"
}

# What the processes that held back each kind of layers had, added up: how many there
# were, and the four counts of TALLY.
declare -A SUM=([private]="0 0 0 0 0" [all]="0 0 0 0 0")
TOTAL=0
summed() {
    for way in private all; do
        set -- ${SUM[$way]}
        echo "$way: $1 processes; private memory of one job written next by the other in rounds in flight together $2 times; of that memory, the other job's copy asked for before the device had done the earlier layer $(( $3 + $4 )) times ($3 in the same stream, $4 in another); of a stream's scratch, $5 times"
    done
}
for (( number = 1; number <= MOST; number++ )); do
    left=$(( ALL - ($(date +%s) - START) ))
    if [ "$left" -lt "$EACH" ]; then
        summed; echo "OUT-OF-TIME $(( number - 1 )) traced processes, none differed, that reuse $TOTAL times, $(( $(date +%s) - START )) s"; exit 7
    fi
    lag=$( [ $(( number % 2 )) = 1 ] && echo private || echo all )
    one "traced-$number-$lag" "$EACH" "$lag"
    told=$?
    [ "$told" = 4 ] && { summed; exit 4; }
    set -- ${SUM[$lag]} $TALLY
    SUM[$lag]="$(( $1 + 1 )) $(( $2 + $6 )) $(( $3 + $7 )) $(( $4 + $8 )) $(( $5 + $9 ))"
    TOTAL=$(( TOTAL + $6 ))
    case $told in
        10) summed; echo "TRACED-A-WRONG-OUTPUT traced-$number-$lag, that reuse $TOTAL times, $(( $(date +%s) - START )) s"; exit 0 ;;
        11) summed; echo "TRACED-A-COPY-OUT-OF-ORDER traced-$number-$lag, that reuse $TOTAL times, $(( $(date +%s) - START )) s"; exit 6 ;;
    esac
    if [ "$number" = 3 ] && [ "$TOTAL" = 0 ]; then
        summed; echo "NO-PRIVATE-MEMORY-OF-ONE-JOB-WRITTEN-NEXT-BY-THE-OTHER 3 traced processes, none differed, $(( $(date +%s) - START )) s"; exit 5
    fi
done
summed
echo "NO-TRACED-RUN-DIFFERED $MOST traced processes, that reuse $TOTAL times, $(( $(date +%s) - START )) s"
exit 2
