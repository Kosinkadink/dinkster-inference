#!/bin/bash
# Looks at two jobs that stream on one CUDA device with the device held back behind the
# threads, with the device script's trace, a fresh process each time:
# memory_reservations_concurrent_cuda.py --streaming --trace with
#
#   --lag all --one-job   once: one job alone, every layer held back;
#   --lag all             once: both jobs, every layer held back;
#   --lag private         for the rest: both jobs, the layers that took memory of their
#                         own held back;
#
# until a process stalls, a forward differs from its model alone, the trace shows a copy
# out of order, or the given number of processes have run. Run alone on the device, from
# the tree this file is in.
#
#   memory_reservations_concurrent_cuda.sh <python> <directory for the logs> [processes at most, default and most 20] [apart]
#
# With `apart` it takes apart a stall of both jobs with every layer held back, and a
# forward that differs, with these processes in this order:
#
#   --torch-only                    the given number at most, and five at most: two
#                                   threads hand the device what the two jobs hand it,
#                                   with PyTorch alone and the same products holding
#                                   every layer back. Nothing of the library and no AIMDO
#                                   is in that process, which is checked. No more of
#                                   them are run after one that found something.
#   --lag all --lag-by sleep        once: both jobs, every layer held back as long by a
#                                   kernel that only spins, in place of the products.
#   --torch-only --one-thread       once: the first with one thread and no other.
#   --torch-only --allocator native once: the first with PyTorch's own allocator.
#
# A process found something where a forward differs from its model alone and the
# process recorded it whole: the layers that differ, how far, and whose weight the first
# of them computed with; or where every forward is right and the device's times say a
# layer read before its copy was done or a copy began in memory before the layer that
# had it before was done; or, of the two jobs, a copy out of order. That is said and the
# next kind of process is run. A stall, a process that did not run what was checked,
# another error, a report or trace that is not whole, or a device not back to idle
# stops everything. A stall with PyTorch alone says a device can stop so with no library
# there, not that the library cannot stop one as well; the two jobs ending well held
# back by a sleep says the products are part of the stall, and nothing of a wrong
# output.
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
# third two-job process where no memory a layer of one job took for itself was yet
# written next by the other job in rounds in flight together, which is the reuse this
# looks at.
#
# Before it ends, however it does, it says for each kind of two-job process how often
# that reuse was had, and how often the other job's copy was asked for before the device
# had done the earlier layer: of that memory, in the earlier copy's stream and in
# another, and of a stream's scratch.
#
# A process says how far it has come as it goes, and writes every mark and record of its
# trace to <log>.markers.txt as it makes them. While it runs, the device's utilization is
# asked for four times a second, into <log>.utilization.txt. One that has not ended after
# 32 s asks the device, without waiting, how far it got at each mark, into
# <log>.markers.txt.stall; after 40 s it writes every thread's stack and ends itself; one
# that is still there after 60 s is ended. That is a stall: everything stops, and what
# the markers and the device's answers say is put here stream by stream, with the
# utilization. Output is cut at 16 MiB. No process is begun with under 60 s left of the
# 570 s all of them have. Nothing is run twice for having failed.
#
# Exit 0: a forward differed and its trace is in the log named last; taken apart, a
# process found something and every kind ran. 2: the processes all ran and none differed
# or found anything. 3: nothing ran. 4: stopped. 5: stopped after three two-job
# processes without that reuse. 6: a copy out of order with right outputs. 7: out of
# time. 8: a process stalled.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TREE=$(cd "$HERE/.." && pwd)
PY=${1:?python} LOGS=${2:?directory for the logs} MOST=${3:-20} ARMS=${4:-held-back}
SCRIPT=$HERE/memory_reservations_concurrent_cuda.py
START=$(date +%s)
ALL=570 EACH=60 WATCH=40
# The milliseconds a sleep holds a layer back: what the lag's products take for a layer on an RTX 5070 Ti.
SLEEP=9.0
case $MOST in ''|*[!0-9]*) echo "STOP: the number of processes is not a number"; exit 3 ;; esac
if [ "$MOST" -lt 1 ] || [ "$MOST" -gt 20 ]; then
    echo "STOP: from 1 to 20 processes are run"; exit 3
fi
if [ "$ARMS" != held-back ] && { [ "$ARMS" != apart ] || [ "$MOST" -gt 5 ]; }; then
    echo "STOP: the fourth argument is apart or nothing, and apart runs five processes with PyTorch alone at most"; exit 3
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

# What a process that stalled left: its markers, what the device said of each mark, and
# the utilization, stream by stream. Whatever goes wrong here is said and stops nothing.
stall() {
    "$PY" - "$LOGS/$1.markers.txt" "$LOGS/$1.utilization.txt" "$1" <<'PYEOF'
import json, sys
from pathlib import Path
markers, utilization, name = sys.argv[1:]


def lines(path):
    """The whole lines of a file of lines, each a list."""
    found = []
    for line in Path(path).read_text(errors="replace").splitlines() if Path(path).exists() else []:
        try:
            found.append(json.loads(line))
        except ValueError:
            pass
    return [line for line in found if isinstance(line, list) and line]


try:
    written, said = lines(markers), lines(markers + ".stall")
    marks = {line[1]: line for line in written if line[0] == "m"}
    records = [line for line in written if line[0] == "r"]
    jobs = next((line[1:] for line in written if line[0] == "jobs"), [])
    whose = {thread: f"the {label} job" for thread, label in zip(jobs, ("first", "second"))}
    print(f"{name}: markers: {len(marks)} marks, {len(records)} records, {sum(line[0] == 'f' for line in written)} forwards begun, "
          f"{sum(line[0] == 'l' for line in written)} layers left; jobs on {len(jobs)} thread(s)")
    for thread in jobs:
        begun = [line for line in written if line[0] == "f" and line[1] == thread]
        left = [line for line in written if line[0] == "l" and line[1] == thread]
        last = next((line for line in reversed(records) if line[3] == thread), None)
        print(f"{name}: {whose[thread]}: {len(begun)} forwards begun, {len(left)} layers left, last left forward {left[-1][2] if left else None} layer {left[-1][3] if left else None}; "
              f"its last record: {None if last is None else f'{last[2]} in forward {last[5]} layer {last[6]}'}")
    # What each mark is of: a copy's beginning or end, the delay or the read of a layer, or a layer's compute done.
    of = {}
    for line in records:
        for part, what in (("begun", "a copy's beginning"), ("done", "a copy's end"), ("lag", "ahead of a layer's delay"), ("first", "a layer's read")):
            mark = line[7].get(part) if isinstance(line[7], dict) else None
            if isinstance(mark, dict) and "m" in mark:
                of[mark["m"]] = f"{what}, {whose.get(line[3], 'another thread')} forward {line[5]} layer {line[6]}"
    for line in written:
        if line[0] == "l" and isinstance(line[4], dict) and "m" in line[4]:
            of[line[4]["m"]] = f"a layer's compute done, {whose.get(line[1], 'another thread')} forward {line[2]} layer {line[3]}"
    turns = []
    for line in records:
        if line[2] == "turn" and line[7].get("stream") not in turns:
            turns.append(line[7].get("stream"))
    if not any(line[0] == "end" for line in said):
        print(f"{name}: the device was not asked how far it got, or the asking did not come back: {len([line for line in said if line[0] == 'q'])} of {len(marks)} marks answered")
    got = {line[1]: line[2] for line in said if line[0] == "q"}
    for stream in sorted({line[2] for line in marks.values()}, key=lambda stream: (stream is not None, turns.index(stream) if stream in turns else len(turns))):
        label = "the stream that computes" if stream is None else f"offload {turns.index(stream)}" if stream in turns else f"stream {stream}"
        mine = sorted(number for number, line in marks.items() if line[2] == stream)
        done = [number for number in mine if got.get(number) is True]
        waiting = [number for number in mine if got.get(number) is False]
        other = len(mine) - len(done) - len(waiting)
        after = sum(number > waiting[0] for number in done) if waiting else 0
        print(f"{name}: {label}: {len(mine)} marks, the device got to {len(done)}, not to {len(waiting)}" + (f", {other} without an answer" if other else "")
              + (f", {after} got to that were made after one it did not get to" if after else ""))
        if done:
            print(f"{name}: {label}: last got to: mark {done[-1]}, {of.get(done[-1], 'of nothing written')}")
        if waiting:
            print(f"{name}: {label}: first not got to: mark {waiting[0]}, {of.get(waiting[0], 'of nothing written')}; "
                  f"made {round(marks[waiting[0]][4] - marks[mine[0]][4], 3)} s after the stream's first mark")
    samples = [line.split(", ") for line in Path(utilization).read_text(errors="replace").splitlines()] if Path(utilization).exists() else []
    percent = [int(sample[1].split()[0]) for sample in samples if len(sample) > 1 and sample[1].split()[:1] and sample[1].split()[0].isdigit()]
    print(f"{name}: device utilization: {len(percent)} samples, percent in the last twenty: {percent[-20:]}")
except Exception as error:
    print(f"{name}: what the stall left could not be read: {type(error).__name__}: {error}")
PYEOF
}

# One process of the device script with the given arguments, ended after the given
# seconds, its output to a log and the device's utilization sampled beside it. `code` is
# then its exit status. Returns 12 where the process stalled, with what it left said.
ran() {
    name=$1 seconds=$2
    shift 2
    began=$(date +%s)
    nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used --format=csv,noheader -lms 250 > "$LOGS/$name.utilization.txt" 2>&1 &
    sampler=$!
    timeout "$seconds" "$PY" -u "$SCRIPT" --rounds 12 --watchdog "$WATCH" --markers "$LOGS/$name.markers.txt" "$@" 2>&1 | head -c 16777216 > "$LOGS/$name.txt"
    code=${PIPESTATUS[0]}
    kill "$sampler" 2>/dev/null
    wait "$sampler" 2>/dev/null
    sleep 1
    echo "$name: exit $code, $(( $(date +%s) - began )) s, log $LOGS/$name.txt $(stat -c %s "$LOGS/$name.txt") bytes sha256 $(sha256sum "$LOGS/$name.txt" | cut -d' ' -f1), device has $(used) MiB in use ($BASE before)"
    echo "$name: markers $( [ -e "$LOGS/$name.markers.txt" ] && wc -l < "$LOGS/$name.markers.txt" || echo no ) lines, utilization $(wc -l < "$LOGS/$name.utilization.txt") samples, most $(cut -d, -f2 "$LOGS/$name.utilization.txt" | tr -cd '0-9\n' | sort -n | tail -1) percent"
    if grep -q '^Timeout (' "$LOGS/$name.txt" || [ "$code" = 124 ] || [ -e "$LOGS/$name.markers.txt.stall" ]; then
        echo "STALLED: $name did not end; its last lines, then what it left"
        tr -cd '\11\12\15\40-\176' < "$LOGS/$name.txt" | tail -40 | cut -c1-600
        stall "$name"
        echo "$name: after it was ended the device has $(used) MiB in use ($BASE before) and $(others) process(es) computing on it"
        return 12
    fi
    return 0
}

# One process of threads with PyTorch alone, ended after the given seconds, two threads
# or one and with the given allocator, then what its log says. Returns 0 where the
# process ran what was checked, with nothing of the library and no AIMDO in it, every
# forward and every layer's output was right, and the device's times say no layer read
# before its copy was done and no copy began in memory before the layer that had it
# before was done; 13 where it found something: a forward differs and the process ended
# by that and recorded it whole, or the device's times are out of that order; 12 where
# it stalled; 4 where all stops for another reason.
plain() {
    ran "$1" "$2" --torch-only $( [ "$3" = 1 ] && echo --one-thread ) $( [ "$4" != cudaMallocAsync ] && echo --allocator "$4" ) || return 12
    "$PY" - "$LOGS/$name.txt" "$SCRIPTSHA" "$TORCH" "$code" "$name" "$3" "$4" <<'PYEOF'
import json, sys
log, script, torch, code, name, threads, allocator = sys.argv[1:]
ROUNDS, LAYERS, WHOSE = 12, 8, ("first", "second")[:int(threads)]
lines = open(log, errors="replace").read().splitlines()
last = max((index for index, line in enumerate(lines) if line.startswith("TWO_THREADS_ONE_DEVICE_TORCH_ONLY_")), default=None)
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
identity, overlap, trace = report.get("identity", {}), report.get("overlap", {}), report.get("trace", {})
differing = overlap.get("forwards_that_differ_from_the_model_alone")
wrong = isinstance(differing, list) and any(differing)
ran = (report.get("way") == "torch_only" and report.get("threads") == len(WHOSE) and identity.get("script_sha256") == script
       and identity.get("library_modules_outside_this_tree") == [] and identity.get("native_libraries") == {}
       and report.get("library_modules_in_the_process") == []
       and report.get("torch") == torch and report.get("allocator") == allocator)
print(f"{name}: ran what was checked: {ran}; threads {report.get('threads')}; modules of the library in the process: {report.get('library_modules_in_the_process')}; "
      f"native AIMDO libraries: {identity.get('native_libraries')}; torch {report.get('torch')}; allocator {report.get('allocator')}; device {report.get('device')}")
print(f"{name}: forwards each thread gave {overlap.get('forwards_each_thread_gave')}; forwards that differ {json.dumps(overlap.get('forwards_that_differ_from_the_model_alone'))}; "
      f"errors the threads ended by {overlap.get('errors_the_threads_ended_by')}; layers left {overlap.get('layers_left')}; "
      f"layers that took memory of their own {overlap.get('layers_that_took_memory_of_their_own')}")
held = trace.get("lag") if isinstance(trace, dict) else None
print(f"{name}: trace records {trace.get('records')}, marks {trace.get('marks')}, errors {trace.get('errors')}; held back: {json.dumps(held)}")
order, copies = trace.get("order"), trace.get("copies")
print(f"{name}: the device's order: {json.dumps(order)[:2000]}; lines of copies {len(copies) if isinstance(copies, list) else None}, layers without every time {trace.get('not_whole')}")
print(f"{name}: layers that differ from the same layer of the model alone: {json.dumps(trace.get('layers'))[:6000]}")
every = [ROUNDS * LAYERS] * len(WHOSE)
ended = (overlap.get("forwards_each_thread_gave") == [ROUNDS] * len(WHOSE) and isinstance(differing, list) and len(differing) == len(WHOSE)
         and overlap.get("errors_the_threads_ended_by") == [] and overlap.get("layers_left") == every)
whole = (trace.get("errors") == [] and isinstance(held, dict) and held.get("way") == "all" and held.get("by") == "products"
         and isinstance(held.get("repeats"), int) and held["repeats"] >= 1 and held.get("one_ms", 0) > 0
         and held.get("layers") == every and isinstance(held.get("ms"), dict)
         and trace.get("not_whole") == 0 and isinstance(copies, list) and len(copies) == sum(every)
         and all(len(copy.split()) == len(trace.get("copies_are", "").split()) for copy in copies)
         and isinstance(order, dict) and isinstance(trace.get("layers"), list)
         and all(isinstance(order.get(count), int) for count in ("layers_that_read_before_their_copy_was_done", "copies_begun_before_the_layer_before_them_there_was_done")))
if not (ran and ended and whole):
    sys.exit(4)
unkept = order["layers_that_read_before_their_copy_was_done"] + order["copies_begun_before_the_layer_before_them_there_was_done"]
if not wrong:
    # Right outputs are not enough: no layer's output may differ, and the device must have kept the order.
    if code != "0" or lines[last] != "TWO_THREADS_ONE_DEVICE_TORCH_ONLY_PASS" or "error" in report or trace["layers"]:
        sys.exit(4)
    if unkept:
        print(f"FOUND {name}: every forward is right, and the device's times are out of order {unkept} time(s)")
    sys.exit(13 if unkept else 0)
# The one error that is looked for: the first thread with a forward that differs, and those forwards, each recorded whole.
rounds = [[each.get("round") for each in mine] for mine in differing]
looked_for = next(f"AssertionError: forwards {mine} of the {whose} thread's model differ from the model alone" for mine, whose in zip(rounds, WHOSE) if mine)
told = {(each.get("thread"), each.get("round")): each.get("the_first_of_them") for each in trace["layers"] if each.get("layers_that_differ")}
recorded = (all(isinstance(each.get("largest"), float) and isinstance(each.get("values"), int) for mine in differing for each in mine)
            and sorted(told) == sorted((whose, each) for mine, whose in zip(rounds, WHOSE) for each in mine)
            and all(isinstance(first, dict) and isinstance(first.get("largest"), float) and isinstance(first.get("values_as_by_the_weight"), dict)
                    and first.get("the_first_runs") and sum(first["values_as_by_the_weight"].values()) == first.get("of") for first in told.values()))
if code != "1" or report.get("error") != looked_for or lines[last] != "TWO_THREADS_ONE_DEVICE_TORCH_ONLY_FAILED " + looked_for or not recorded:
    print(f"{name}: a forward differs, and the exit status, the error and what was recorded of it do not agree or are not whole")
    sys.exit(4)
print(f"FOUND {name}: forwards {rounds} differ from the model alone, recorded whole; the device's times are out of order {unkept} time(s)")
sys.exit(13)
PYEOF
    told=$?
    if [ "$code" != 0 ] && [ "$code" != 1 ]; then
        echo "STOP: $name ended with $code"; tr -cd '\11\12\15\40-\176' < "$LOGS/$name.txt" | tail -25 | cut -c1-600; return 4
    fi
    if [ "$told" != 0 ] && [ "$told" != 13 ]; then
        echo "STOP: $name did not run what was checked, ended another way than by a forward that differs, or its report or trace is not whole"; tr -cd '\11\12\15\40-\176' < "$LOGS/$name.txt" | tail -25 | cut -c1-600; return 4
    fi
    if [ "$(others)" != 0 ] || [ "$(used)" -gt $(( BASE + 64 )) ]; then
        echo "STOP: the device did not come back to idle after $name"; return 4
    fi
    return "$told"
}

# One process, ended after the given seconds, that holds back the given layers, of both
# jobs or of one, by products or by a sleep, then what its log says. Returns 0 where it
# ran what was checked and nothing differed, 10 where a forward differed, 11 where none
# did and a copy was out of order, 12 where the process stalled, 4 where all stops for
# another reason. TALLY is then how often the process had the reuse that is
# looked at; how often the other job's copy was there asked for before the device had done
# the earlier layer, in the earlier copy's stream and in another; and how often that was
# so of the copies of the two jobs into a stream's scratch.
one() {
    lag=$3 jobs=$4 by=$5
    ran "$1" "$2" --streaming --trace --lag "$lag" $( [ "$jobs" = 1 ] && echo --one-job ) $( [ "$by" = sleep ] && echo --lag-by sleep --lag-ms "$SLEEP" ) || return 12
    said=$("$PY" - "$LOGS/$name.txt" "$SCRIPTSHA" "$LIB" "$LIBSHA" "$TORCH" "$code" "$name" "$lag" "$jobs" "$by" <<'PYEOF'
import json, re, sys
log, script, lib, libsha, torch, code, name, lag, jobs, by = sys.argv[1:]
ROUNDS, LAYERS, WHOSE = 12, 8, ("first", "second")[:int(jobs)]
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
print(f"{name}: ran what was checked: {ran}; traced: {report.get('traced')}; lag: {report.get('lag')}; one job: {report.get('one_job')}; torch {report.get('torch')}; allocator {report.get('allocator')}; device {report.get('device')}")
differing = overlap.get("forwards_that_differ_from_the_model_alone")
print(f"{name}: forwards that differ {json.dumps(differing)}; errors the jobs ended by {overlap.get('errors_the_jobs_ended_by')}")
print(f"{name}: streamed {overlap.get('weights_given_none_and_streamed')}, asked for scratch {overlap.get('layers_that_asked_for_a_streams_scratch')}, "
      f"found it held {overlap.get('of_them_found_it_held')}, scratch grown {overlap.get('scratch_grown_mib')} MiB, "
      f"rounds begun inside the other job's {overlap.get('rounds_begun_inside_a_round_of_the_other_job')}")
if not ran or report.get("lag") != lag or report.get("one_job") != (len(WHOSE) == 1) or differing is None or len(differing) != len(WHOSE) or overlap.get("errors_the_jobs_ended_by"):
    sys.exit(4)
# The one error that is looked for: the first job with a forward that differs, and those forwards.
rounds = [[each.get("round") for each in mine] for mine in differing]
looked_for = next((f"AssertionError: forwards {mine} of the {whose} job's model differ from the model alone"
                   for mine, whose in zip(rounds, WHOSE) if mine), None)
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
    if not isinstance(again, dict) or not isinstance(evidence, dict) or not isinstance(jobs, list) or len(jobs) != len(WHOSE):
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
    if sorted((copy["job"], int(copy["round"]), int(copy["layer"])) for copy in inside) != sorted((job, each, layer) for job in WHOSE for each in range(ROUNDS) for layer in range(LAYERS)):
        return "the copies of the overlap are not one for each layer of each round of each job"
    if len(evidence.get("rounds", [])) != len(WHOSE) * ROUNDS:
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
    if not isinstance(held, dict) or held.get("way") != lag or held.get("by") != by or not isinstance(held.get("repeats"), int) or held["repeats"] < 1 or not held.get("one_ms", 0) > 0:
        return f"the layers were not held back as asked: {json.dumps(held)[:300]}"
    expected = [ROUNDS * LAYERS if lag == "all" else job["weights_copied_to"].get("private memory", 0) for job in jobs]
    slowed = [sum(copy["job"] == job and copy["lag_ms"] != "-" and (lag == "all" or copy["to"] == "private_memory") for copy in inside) for job in WHOSE]
    if held.get("layers") != expected + [0] * (2 - len(WHOSE)) or slowed != expected or sum(copy["lag_ms"] != "-" for copy in inside) != sum(expected):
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
expected = [(f"the {whose} job", each) for mine, whose in zip(rounds, WHOSE) for each in mine[:4]]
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

# What the two-job processes that held back each kind of layers had, added up: how many
# there were, and the four counts of TALLY.
declare -A SUM=([private]="0 0 0 0 0" [all]="0 0 0 0 0")
TOTAL=0 BOTH=0
summed() {
    for way in all private; do
        set -- ${SUM[$way]}
        echo "$way: $1 two-job processes; private memory of one job written next by the other in rounds in flight together $2 times; of that memory, the other job's copy asked for before the device had done the earlier layer $(( $3 + $4 )) times ($3 in the same stream, $4 in another); of a stream's scratch, $5 times"
    done
}
# Taken apart: each kind of process in its turn. One that found something is named at
# the end; a stall, a stop or no time left ends everything here.
if [ "$ARMS" = apart ]; then
    FOUND="" RAN=0
    step() {
        if [ $(( ALL - ($(date +%s) - START) )) -lt "$EACH" ]; then
            summed; echo "OUT-OF-TIME before $2, $RAN processes, something found in [${FOUND# }], $(( $(date +%s) - START )) s"; exit 7
        fi
        RAN=$(( RAN + 1 ))
        case $1 in
            torch) plain "$2" "$EACH" 2 cudaMallocAsync ;;
            one-thread) plain "$2" "$EACH" 1 cudaMallocAsync ;;
            native) plain "$2" "$EACH" 2 native ;;
            sleep) one "$2" "$EACH" all 2 sleep ;;
        esac
        told=$?
        [ "$told" = 12 ] && { summed; echo "STALLED $2, $(( $(date +%s) - START )) s"; exit 8; }
        [ "$told" = 4 ] && { summed; exit 4; }
        [ "$told" != 0 ] && FOUND="$FOUND $2"
        return 0
    }
    for (( number = 1; number <= MOST; number++ )); do
        step torch "traced-$number-torch-only"
        [ "$told" != 0 ] && { number=$(( number + 1 )); break; }
    done
    step sleep "traced-$number-all-sleep"
    set -- ${SUM[all]} $TALLY
    SUM[all]="$(( $1 + 1 )) $(( $2 + $6 )) $(( $3 + $7 )) $(( $4 + $8 )) $(( $5 + $9 ))"
    [ "$told" = 10 ] && echo "FOUND traced-$number-all-sleep: a forward of the two jobs differs, and its trace is in that log"
    [ "$told" = 11 ] && echo "FOUND traced-$number-all-sleep: a copy of the two jobs was out of order with right outputs"
    step one-thread "traced-$(( number + 1 ))-torch-only-one-thread"
    step native "traced-$(( number + 2 ))-torch-only-native-allocator"
    summed
    echo "TAKEN-APART $RAN processes, none stalled, something found in [${FOUND# }], $(( $(date +%s) - START )) s"
    [ -n "$FOUND" ] && exit 0
    exit 2
fi
for (( number = 1; number <= MOST; number++ )); do
    left=$(( ALL - ($(date +%s) - START) ))
    if [ "$left" -lt "$EACH" ]; then
        summed; echo "OUT-OF-TIME $(( number - 1 )) traced processes, none differed, that reuse $TOTAL times, $(( $(date +%s) - START )) s"; exit 7
    fi
    by=products
    case $number in
        1) lag=all jobs=1 name=traced-1-one-job-all ;;
        2) lag=all jobs=2 name=traced-2-all ;;
        *) lag=private jobs=2 name=traced-$number-private ;;
    esac
    one "$name" "$EACH" "$lag" "$jobs" "$by"
    told=$?
    [ "$told" = 12 ] && { summed; echo "STALLED $name, $(( $(date +%s) - START )) s"; exit 8; }
    [ "$told" = 4 ] && { summed; exit 4; }
    if [ "$jobs" = 2 ]; then
        set -- ${SUM[$lag]} $TALLY
        SUM[$lag]="$(( $1 + 1 )) $(( $2 + $6 )) $(( $3 + $7 )) $(( $4 + $8 )) $(( $5 + $9 ))"
        TOTAL=$(( TOTAL + $6 )) BOTH=$(( BOTH + 1 ))
    fi
    case $told in
        10) summed; echo "TRACED-A-WRONG-OUTPUT $name, that reuse $TOTAL times, $(( $(date +%s) - START )) s"; exit 0 ;;
        11) summed; echo "TRACED-A-COPY-OUT-OF-ORDER $name, that reuse $TOTAL times, $(( $(date +%s) - START )) s"; exit 6 ;;
    esac
    if [ "$jobs" = 2 ] && [ "$BOTH" = 3 ] && [ "$TOTAL" = 0 ]; then
        summed; echo "NO-PRIVATE-MEMORY-OF-ONE-JOB-WRITTEN-NEXT-BY-THE-OTHER 3 two-job processes, none differed, $(( $(date +%s) - START )) s"; exit 5
    fi
done
summed
echo "NO-TRACED-RUN-DIFFERED $MOST traced processes, that reuse $TOTAL times, $(( $(date +%s) - START )) s"
exit 2
