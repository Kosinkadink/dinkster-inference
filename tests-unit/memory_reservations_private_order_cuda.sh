#!/bin/bash
# Looks at the order of a private cast's write on one CUDA device: memory a layer takes
# for itself is allocated in the stream that computes and written in an offload stream,
# and the allocator may give a layer the memory the layer before it has just given back,
# with that layer's read still to come. Two trees of the library are compared, which
# differ in whether the offload stream is made to wait for the stream that computes once
# the memory is allocated (`model_management.allocate_private_cast`). Every process is
# memory_reservations_concurrent_cuda.py of the tree this file is in, fresh each time.
# Run alone on the device.
#
#   memory_reservations_private_order_cuda.sh <python> <directory for the logs> <tree without the wait> <tree with it> [sets, of A B C, default B]
#
# Set B, the library, one job (--streaming --one-job --trace), in this order:
#
#   b-1-base-held-lag    the tree without the wait, the scratch of every stream held, so
#                        every layer takes memory of its own, every layer held back by a
#                        sleep;
#   b-2-wait-held-lag    the same with the tree that waits;
#   b-3-base-scratch     the tree without the wait, the scratch free, nothing held back;
#   b-4-base-held        the tree without the wait, the scratch held, nothing held back;
#   b-5-wait-held        the tree that waits, the scratch held, nothing held back.
#
# Set A, PyTorch alone on one thread with nothing of the library in the process
# (--torch-only --one-thread --own-memory --drop), every layer held back by a sleep:
#
#   a-1-torch-drop       the offload stream is not made to wait;
#   a-2-torch-drop-wait  it is (--wait).
#
# Set C, PyTorch alone on two threads, every layer held back by products, the first row of
# a weight in memory of its own read back (--torch-only --read-back): c-1 to c-5, and no
# more after one that found something.
#
# What a process had is said in a line that begins RESULT: the copies to memory of a
# layer's own, how many of them went to memory an earlier copy went to, in another stream
# than it, and began before that layer had computed or was to read; the forwards that
# differ from the model alone; the copies that began, and were done, before the layer
# ahead of them had computed; and the median of the rounds, in the device's milliseconds.
# A process found something where a forward differs and the process recorded it whole,
# or where a copy to memory an earlier copy went to began before that layer had computed.
# No copy to memory an earlier copy went to says nothing of the order.
#
# EXPECT_TREE, EXPECT_SCRIPT and EXPECT_LIB are this tree's commit and the sha256 of the
# device script and of the installed native AIMDO library; EXPECT_BASE and EXPECT_WAIT
# the commits of the two trees of the library; EXPECT_TORCH is PyTorch's version and
# EXPECT_DEVICE the UUID of the one device, which must be the one made visible in
# CUDA_VISIBLE_DEVICES. Nothing runs where one of them differs, a tree has changes,
# another process computes on the device, or under 4 GiB of it is free.
#
# A process says how far it has come as it goes, and writes every mark and record of its
# trace to <log>.markers.txt as it makes them. While it runs, the device's utilization is
# asked for four times a second, into <log>.utilization.txt. One that has not ended after
# 32 s asks the device, without waiting, how far it got at each mark, into
# <log>.markers.txt.stall; after 40 s it writes every thread's stack and ends itself; one
# that is still there after 60 s is ended. That is a stall, and everything stops.
# Everything stops as well after a process that ended another way than well or by a
# forward that differs, that ran another script, tree, library module, native library,
# PyTorch or allocator than the ones checked or did not do what it was asked to, whose
# report or trace is not whole, or that did not give the device back. Output is cut at
# 16 MiB. No process is begun with under 60 s left of the 570 s all of them have. Nothing
# is run twice.
#
# Exit 0: every process of the sets ran, and something was found in the ones named last.
# 2: every process ran and none found anything. 3: nothing ran. 4: stopped. 7: out of
# time. 8: a process stalled.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TREE=$(cd "$HERE/.." && pwd)
PY=${1:?python} LOGS=${2:?directory for the logs} BASE_TREE=${3:?tree without the wait} WAIT_TREE=${4:?tree with the wait} SETS=${5:-B}
SCRIPT=$HERE/memory_reservations_concurrent_cuda.py
START=$(date +%s)
ALL=570 EACH=60 WATCH=40
# The milliseconds a sleep holds a layer back: what the lag's products take for a layer on an RTX 5070 Ti.
SLEEP=9.0
case $SETS in ''|*[!ABC]*) echo "STOP: the sets are of A, B and C"; exit 3 ;; esac
BASE_TREE=$(cd "$BASE_TREE" 2>/dev/null && pwd) && WAIT_TREE=$(cd "$WAIT_TREE" 2>/dev/null && pwd) || { echo "STOP: a tree of the library is not there"; exit 3; }
mkdir -p "$LOGS" || exit 3
unset PYTHONHOME PYTHONPATH PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
export PYTHONDONTWRITEBYTECODE=1

used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
others() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | wc -l; }

LIB=$("$PY" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("dinkster_aimdo.control").origin).resolve().parent / "aimdo.so")') || exit 3
LIBSHA=$(sha256sum "$LIB" | cut -d' ' -f1)
SCRIPTSHA=$(sha256sum "$SCRIPT" | cut -d' ' -f1)
for each in "$TREE" "$BASE_TREE" "$WAIT_TREE"; do
    echo "tree $each $(git -C "$each" rev-parse HEAD) changed=[$(git -C "$each" status --short | tr '\n' ' ')]"
done
echo "script $SCRIPTSHA"
echo "python $PY $("$PY" -c 'import sys, importlib.metadata as m; print(sys.version.split()[0], "dinkster-aimdo", m.version("dinkster-aimdo"))')"
echo "native $LIB $LIBSHA"
echo "device $(nvidia-smi --query-gpu=uuid,name,memory.used,memory.total --format=csv,noheader) visible=${CUDA_VISIBLE_DEVICES-unset}"
echo "sets $SETS"
if [ -n "$(git -C "$TREE" status --short)" ] || [ "$(git -C "$TREE" rev-parse HEAD)" != "${EXPECT_TREE:?}" ]; then
    echo "STOP: the tree is not the commit that was to run, or has changes"; exit 3
fi
if [ -n "$(git -C "$BASE_TREE" status --short)" ] || [ "$(git -C "$BASE_TREE" rev-parse HEAD)" != "${EXPECT_BASE:?}" ] \
    || [ -n "$(git -C "$WAIT_TREE" status --short)" ] || [ "$(git -C "$WAIT_TREE" rev-parse HEAD)" != "${EXPECT_WAIT:?}" ]; then
    echo "STOP: a tree of the library is not the commit that was to run, or has changes"; exit 3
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

# One process of the device script with the given arguments, ended after EACH seconds,
# its output to a log and the device's utilization sampled beside it. `code` is then its
# exit status. Returns 12 where the process stalled.
ran() {
    name=$1
    shift
    began=$(date +%s)
    nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used --format=csv,noheader -lms 250 > "$LOGS/$name.utilization.txt" 2>&1 &
    sampler=$!
    timeout "$EACH" "$PY" -u "$SCRIPT" --rounds 12 --watchdog "$WATCH" --markers "$LOGS/$name.markers.txt" "$@" 2>&1 | head -c 16777216 > "$LOGS/$name.txt"
    code=${PIPESTATUS[0]}
    kill "$sampler" 2>/dev/null
    wait "$sampler" 2>/dev/null
    sleep 1
    echo "$name: exit $code, $(( $(date +%s) - began )) s, log $LOGS/$name.txt $(stat -c %s "$LOGS/$name.txt") bytes sha256 $(sha256sum "$LOGS/$name.txt" | cut -d' ' -f1), device has $(used) MiB in use ($BASE before)"
    echo "$name: markers $( [ -e "$LOGS/$name.markers.txt" ] && wc -l < "$LOGS/$name.markers.txt" || echo no ) lines, utilization $(wc -l < "$LOGS/$name.utilization.txt") samples, most $(cut -d, -f2 "$LOGS/$name.utilization.txt" | tr -cd '0-9\n' | sort -n | tail -1) percent"
    if grep -q '^Timeout (' "$LOGS/$name.txt" || [ "$code" = 124 ] || [ -e "$LOGS/$name.markers.txt.stall" ]; then
        echo "STALLED: $name did not end; its last lines"
        tr -cd '\11\12\15\40-\176' < "$LOGS/$name.txt" | tail -40 | cut -c1-600
        echo "$name: what the device said of its marks: $( [ -e "$LOGS/$name.markers.txt.stall" ] && wc -l < "$LOGS/$name.markers.txt.stall" || echo no ) lines in $LOGS/$name.markers.txt.stall"
        echo "$name: after it was ended the device has $(used) MiB in use ($BASE before) and $(others) process(es) computing on it"
        return 12
    fi
    return 0
}

# What the log of the process just run says. The arguments are the kind (torch or
# library), the threads or jobs, what holds the layers back (sleep, products or none),
# and what the process was asked for: of PyTorch alone, own, drop, wait and read, each 1
# or 0; of the library, the tree and whether the scratch was held. Returns 0 where the
# process ran what was checked and found nothing, 13 where it found something, 4 where
# all stops.
looked() {
    "$PY" - "$LOGS/$name.txt" "$SCRIPTSHA" "$LIB" "$LIBSHA" "$TORCH" "$code" "$name" "$@" <<'PYEOF'
import json, re, statistics, sys
log, script, lib, libsha, torch, code, name, kind, count, by, *asked = sys.argv[1:]
ROUNDS, LAYERS, count = 12, 8, int(count)
every = [ROUNDS * LAYERS] * count
lines = open(log, errors="replace").read().splitlines()
ends = "TWO_THREADS_ONE_DEVICE_TORCH_ONLY_" if kind == "torch" else "DISTINCT_MODELS_ONE_DEVICE_"
last = max((index for index, line in enumerate(lines) if line.startswith(ends)), default=None)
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
if not isinstance(trace, dict) or not isinstance(overlap, dict):
    print(f"{name}: no overlap or no trace in the report")
    sys.exit(4)
differing = overlap.get("forwards_that_differ_from_the_model_alone")
held, again, ahead, rounds = trace.get("lag"), trace.get("given_again"), trace.get("ahead"), trace.get("rounds_ms")
same = identity.get("script_sha256") == script and report.get("torch") == torch and report.get("allocator") == "cudaMallocAsync"
if kind == "torch":
    own, drop, wait, read = (each == "1" for each in asked)
    WHOSE, who = ("first", "second")[:count], "thread"
    ran = (same and report.get("way") == "torch_only" and report.get("threads") == count and identity.get("library_modules_outside_this_tree") == []
           and identity.get("native_libraries") == {} and report.get("library_modules_in_the_process") == []
           and [report.get(each) for each in ("own_memory", "drop", "wait", "read_back")] == [own, drop, wait, read])
    print(f"{name}: ran what was checked: {ran}; threads {report.get('threads')}; own memory {report.get('own_memory')}, drop {report.get('drop')}, wait {report.get('wait')}, "
          f"read back {report.get('read_back')}; modules of the library in the process: {report.get('library_modules_in_the_process')}; "
          f"native AIMDO libraries: {identity.get('native_libraries')}; torch {report.get('torch')}; allocator {report.get('allocator')}; device {report.get('device')}")
    took, errors = overlap.get("layers_that_took_memory_of_their_own"), overlap.get("errors_the_threads_ended_by")
    back, copies = trace.get("rows_read_back"), trace.get("copies")
    done = (overlap.get("forwards_each_thread_gave") == [ROUNDS] * count and overlap.get("layers_left") == every and (not own or took == every)
            and trace.get("not_whole") == 0 and isinstance(copies, list) and len(copies) == sum(every) and isinstance(trace.get("order"), dict)
            and isinstance(trace.get("layers"), list) and isinstance(back, dict) and back.get("layers") == (sum(took) if read and isinstance(took, list) else 0)
            and isinstance(back.get("differ_from_the_weight"), list))
    lagged = isinstance(held, dict) and held.get("way") == "all" and held.get("by") == by and held.get("layers") == every and isinstance(held.get("ms"), dict)
    print(f"{name}: forwards each thread gave {overlap.get('forwards_each_thread_gave')}; layers left {overlap.get('layers_left')}; layers that took memory of their own {took}; "
          f"the device's order: {json.dumps(trace.get('order'))[:1500]}")
    print(f"{name}: rows read back: {json.dumps(back)[:3000]}")
    print(f"{name}: layers that differ from the same layer of the model alone: {json.dumps(trace.get('layers'))[:6000]}")
    told = {(each.get("thread"), each.get("round")) for each in trace.get("layers") or [] if each.get("layers_that_differ") and isinstance(each.get("the_first_of_them"), dict)}
else:
    tree, scratch_held = asked[0], asked[1] == "1"
    WHOSE, who = ("first",), "job"
    ran = (same and identity.get("library_tree") == tree and identity.get("library_modules_outside_this_tree") == [] and identity.get("native_libraries") == {lib: libsha}
           and report.get("one_job") is True and report.get("scratch_held") is scratch_held and report.get("traced") is True
           and report.get("lag") == (None if by == "none" else "all"))
    print(f"{name}: ran what was checked: {ran}; library {identity.get('library_tree')}; scratch held {report.get('scratch_held')}; lag {report.get('lag')}; "
          f"one job {report.get('one_job')}; torch {report.get('torch')}; allocator {report.get('allocator')}; device {report.get('device')}")
    jobs, errors = trace.get("jobs"), overlap.get("errors_the_jobs_ended_by")
    to = jobs[0].get("weights_copied_to") if isinstance(jobs, list) and len(jobs) == 1 and isinstance(jobs[0], dict) else None
    done = (overlap.get("forwards_each_job_gave") == [ROUNDS] and to == {"private memory" if scratch_held else "a stream's scratch": ROUNDS * LAYERS}
            and jobs[0].get("layers_left") == ROUNDS * LAYERS and isinstance(trace.get("wrong"), list) and isinstance(trace.get("memory_written_again"), dict))
    lagged = (held is None) if by == "none" else (isinstance(held, dict) and held.get("way") == "all" and held.get("by") == by
                                                  and held.get("layers") == [ROUNDS * LAYERS, 0] and isinstance(held.get("ms"), dict))
    print(f"{name}: forwards the job gave {overlap.get('forwards_each_job_gave')}; weights copied to {json.dumps(to)}; scratch claims {json.dumps(jobs[0].get('scratch_claims')) if to is not None else None}; "
          f"every pair of copies to one place within the job: {json.dumps((trace.get('memory_written_again') or {}).get('within_a_job'))}")
    for each in trace.get("wrong") or []:
        print(f"{name}: round {each.get('round')}: layers that differ {each.get('layers_that_differ')}, "
              f"written there before it had computed by {[copy.get('by') for copy in each.get('written_there_before_it_had_computed', [])]}, "
              f"computed with {json.dumps(each.get('computed_with'))}")
    told = {("first", each.get("round")) for each in trace.get("wrong") or [] if "error" not in each and each.get("layers_that_differ")}
print(f"{name}: forwards that differ {json.dumps(differing)}; errors the {who}s ended by {errors}; trace errors {trace.get('errors')}; held back: {json.dumps(held)}")
counts = ("copies_to_memory_of_a_layers_own", "to_memory_an_earlier_copy_went_to", "in_another_stream_than_that_copy",
          "begun_before_that_layer_had_computed", "begun_before_that_layer_was_to_read")
whole = (trace.get("errors") == [] and errors == [] and isinstance(differing, list) and len(differing) == count
         and isinstance(again, dict) and all(isinstance(again.get(each), int) for each in counts)
         and isinstance(ahead, dict) and all(isinstance(each, int) for each in ahead.values()) and ahead.get("layers_with_a_layer_before_them") == count * ROUNDS * (LAYERS - 1)
         and isinstance(rounds, dict) and len(rounds) == count * ROUNDS and all(isinstance(each, float) for each in rounds.values()))
if not (ran and done and lagged and whole):
    print(f"{name}: did what it was asked to: {done}; held back as asked: {lagged}; report and trace whole: {whole}")
    sys.exit(4)
# A forward that differs is the one error a process may end by, and is recorded for each such forward.
wrong = [[each.get("round") for each in mine] for mine in differing]
looked_for = next((f"AssertionError: forwards {mine} of the {whose} {who}'s model differ from the model alone" for mine, whose in zip(wrong, WHOSE) if mine), None)
passed = re.search(r"_(PASS|INCONCLUSIVE)\b", lines[last]) is not None and "error" not in report
if looked_for is None and not (code == "0" and passed):
    print(f"{name}: no forward differs, and the process did not end well")
    sys.exit(4)
recorded = sorted(told) == sorted((whose, each) for mine, whose in zip(wrong, WHOSE) for each in mine[:4 if kind == "library" else None])
if looked_for is not None and not (code == "1" and report.get("error") == looked_for and lines[last].endswith("_FAILED " + looked_for) and recorded):
    print(f"{name}: a forward differs, and the exit status, the error and what was recorded of it do not agree or are not whole")
    sys.exit(4)
print(f"{name}: memory given again: {json.dumps(again)[:3000]}")
print(f"RESULT {name}: copies to memory of a layer's own {again[counts[0]]}, of them to memory an earlier copy went to {again[counts[1]]} "
      f"({again[counts[2]]} in another stream), begun before that layer had computed {again[counts[3]]}, before it was to read {again[counts[4]]}; "
      f"forwards that differ {json.dumps(wrong)}; of {ahead['layers_with_a_layer_before_them']} layers with a layer ahead, copies begun before it had computed "
      f"{ahead['copies_begun_before_that_layer_had_computed']}, done before {ahead['copies_done_before_that_layer_had_computed']}; "
      f"median round {statistics.median(rounds.values()):.3f} ms, least {min(rounds.values()):.3f}, most {max(rounds.values()):.3f}")
sys.exit(13 if looked_for is not None or again[counts[3]] else 0)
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

FOUND="" RAN=0
# One process by its name, then the checker's arguments after --, then the device script's.
step() {
    if [ $(( ALL - ($(date +%s) - START) )) -lt "$EACH" ]; then
        echo "OUT-OF-TIME before $1, $RAN processes, something found in [${FOUND# }], $(( $(date +%s) - START )) s"; exit 7
    fi
    RAN=$(( RAN + 1 ))
    local mine=$1 check=()
    shift
    while [ "$1" != -- ]; do check+=("$1"); shift; done
    shift
    ran "$mine" "$@" || { echo "STALLED $mine, $RAN processes, something found in [${FOUND# }], $(( $(date +%s) - START )) s"; exit 8; }
    looked "${check[@]}"
    told=$?
    [ "$told" = 4 ] && { echo "STOPPED at $mine, $RAN processes, something found in [${FOUND# }], $(( $(date +%s) - START )) s"; exit 4; }
    [ "$told" != 0 ] && FOUND="$FOUND $mine"
    return 0
}
library() { step "$1" library 1 "$4" "$2" "$3" -- --library "$2" --streaming --one-job --trace $( [ "$3" = 1 ] && echo --scratch-held ) $( [ "$4" = sleep ] && echo --lag all --lag-by sleep --lag-ms "$SLEEP" ); }
case $SETS in *B*)
    library b-1-base-held-lag "$BASE_TREE" 1 sleep
    library b-2-wait-held-lag "$WAIT_TREE" 1 sleep
    library b-3-base-scratch "$BASE_TREE" 0 none
    library b-4-base-held "$BASE_TREE" 1 none
    library b-5-wait-held "$WAIT_TREE" 1 none ;;
esac
case $SETS in *A*)
    step a-1-torch-drop torch 1 sleep 1 1 0 0 -- --torch-only --one-thread --own-memory --drop --lag-by sleep --lag-ms "$SLEEP"
    step a-2-torch-drop-wait torch 1 sleep 1 1 1 0 -- --torch-only --one-thread --own-memory --drop --wait --lag-by sleep --lag-ms "$SLEEP" ;;
esac
case $SETS in *C*)
    for (( number = 1; number <= 5; number++ )); do
        step "c-$number-torch-read-back" torch 2 products 0 0 0 1 -- --torch-only --read-back
        [ "$told" != 0 ] && break
    done ;;
esac
echo "PRIVATE-ORDER sets $SETS, $RAN processes, none stalled, something found in [${FOUND# }], $(( $(date +%s) - START )) s"
[ -n "$FOUND" ] && exit 0
exit 2
