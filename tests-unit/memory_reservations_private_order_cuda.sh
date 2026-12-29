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
#   memory_reservations_private_order_cuda.sh <python> <directory for the logs> <tree without the wait> <tree with it> [sets, of A B C Z P D W H R S, default A B C]
#
# Set B, the library, one job with the scratch of every stream held, so that every layer
# takes memory of its own on the streams in turn, every layer held back by a sleep
# (--streaming --one-job --scratch-held --trace --lag all --lag-by sleep):
#
#   b-1-base-held-lag    the tree without the wait;
#   b-2-wait-held-lag    the tree that waits.
#
# Set A, PyTorch alone on one thread with nothing of the library in the process
# (--torch-only --one-thread --own-memory --drop), every layer held back by a sleep:
#
#   a-1-torch-drop       the offload stream is not made to wait;
#   a-2-torch-drop-wait  it is (--wait).
#
# Set C, PyTorch alone on two threads, every layer held back by products, memory of a
# layer's own kept until the device has read it, and the first row of a weight in such
# memory read back (--torch-only --read-back):
#
#   c-1-torch-read-back       the offload stream is not made to wait;
#   c-2-torch-read-back-wait  it is (--wait).
#
# Set Z, ten pairs of processes of set C's kind, for how often memory a layer has taken
# for itself does not read as the weight that was copied there, in four cells of five:
# the reading behind the copy made (behind) or left out with its rows (plain,
# --no-written), and the offload stream made to wait or not. The pairs are behind and
# plain in turn, and which process of a pair comes first is balanced within each:
#
#   z-01-behind-no-wait  z-01-behind-wait     z-02-plain-wait      z-02-plain-no-wait
#   z-03-behind-wait     z-03-behind-no-wait  z-04-plain-no-wait   z-04-plain-wait
#   z-05-behind-no-wait  z-05-behind-wait     z-06-plain-wait      z-06-plain-no-wait
#   z-07-behind-wait     z-07-behind-no-wait  z-08-plain-no-wait   z-08-plain-wait
#   z-09-behind-no-wait  z-09-behind-wait     z-10-plain-wait      z-10-plain-no-wait
#
# A process of set Z that stalls is counted and not run again, and the set goes on only
# where the device came back: no process of it is left, nothing computes on the device,
# its memory in use is within 64 MiB of what it was, a fresh process that makes a small
# product on it and waits says so within 30 s, and the kernel log has no line of the
# driver since this began. Everything stops at the second stall among the processes
# that wait, or among those that do not. Where a process that waits finds something,
# everything stops once its pair is done. The kernel log must be readable, and a line
# of the driver in it after any process stops everything.
#
# Set P, the delay alone (--torch-only --products): two threads hand the device the
# products that hold a layer back and nothing else, no weight, no copy from the host and
# no offload stream, 48 rounds each. Three arms of five processes: both threads in one
# stream made for it (shared), each in a stream made for it (own), and both in one
# stream made for it with a sleep of the same length for the products (sleep). Over
# five rounds the arms change places:
#
#   p-1-shared p-1-own p-1-sleep    p-2-own p-2-sleep p-2-shared    p-3-sleep p-3-shared p-3-own
#   p-4-shared p-4-sleep p-4-own    p-5-own p-5-shared p-5-sleep
#
# A process must have been in the streams its arm says, by the device's own ids of them,
# and every product must be 4096.0 everywhere; a product with another value is what a
# process of this set may find. A process that stalls is treated as in set Z, and
# everything stops at the second stall of an arm.
#
# Set D, the delay alone as in set P, in five pairs: both threads in the default stream
# (default) and both in one stream made for it (shared), the first of a pair default
# and shared in turn:
#
#   d-1-default d-1-shared    d-2-shared d-2-default    d-3-default d-3-shared
#   d-4-shared d-4-default    d-5-default d-5-shared
#
# Set W, ten pairs of the process of set Z that does not wait and makes the reading
# behind the copy (--torch-only --read-back): unchanged, and with each thread making
# one product of the delay and waiting for the device before the barrier the threads
# start their rounds from (--first-product). Unchanged is first in the odd pairs:
#
#   w-01-unchanged w-01-first-product    w-02-first-product w-02-unchanged    ...
#
# Set H, ten pairs of the same process: unchanged, and with each thread asking for its
# cuBLAS handle and waiting for the device before that barrier (--first-handle), so
# that the handle is taken or created ahead and the thread's first product stays in the
# rounds. Unchanged is first in the odd pairs:
#
#   h-01-unchanged h-01-first-handle    h-02-first-handle h-02-unchanged    ...
#
# In sets W and H a process that stalls is treated as in set Z, and everything stops at
# the second stall of the unchanged processes, or of the others. A process that finds
# something stops nothing.
#
# Set R, one thread and PyTorch alone, which is cublas_workspace_reuse_cuda.py beside this
# file and not the script of the other sets: a product handed over ahead of memory that
# is taken and written from another stream. Five rounds of its three conditions, the
# first of a round each in turn, four trials a process:
#
#   r-1-no-wait r-1-wait r-1-no-product    r-2-wait r-2-no-product r-2-no-wait    ...
#
# no-wait    two products, then the memory, written by a stream that was not made to wait;
# wait       the same with that stream made to wait for the stream that computes;
# no-product no product, and no wait.
#
# A process of it that stalls is treated as in set Z, and everything stops at the second
# stall of a condition. A trial whose memory differs from what was copied, or whose
# products did not give the product, stops nothing. What a stalled process had handed
# over, and what the device then said of its marks, is said from its markers files.
#
# Set S, the same script with --no-hold: no hold and no probe, one product, and nothing
# done ahead of the trials, so that the product runs as it is handed over and the first
# trial's is the first of the process. Three processes of each condition, the two controls
# first and the processes that do not wait last:
#
#   s-1-wait s-1-no-product s-2-wait s-2-no-product s-3-wait s-3-no-product    s-1-no-wait s-2-no-wait s-3-no-wait
#
# A control that stalls stops everything. The processes that do not wait are where a
# stall is expected: each of the three may stall, each stall followed by the checks of
# the device as in set Z. Set S is not begun where a process of set R that waits, or
# that hands over no product, stalled before it.
#
# Six processes at most for A, B and C, twenty each for Z, W and H, fifteen for P and R,
# ten for D and nine for S, each once.
#
# The model alone, which PyTorch's forwards are compared with, is a forward with every
# weight resident on the device, read back as the host has it, and left untouched; the
# forwards through scratch ahead of the two threads must equal it. With --read-back the
# first row of a weight on its way to memory of its own is read from the pinned host
# memory (source), within the offload stream behind the copy (written), and within the
# stream that computes around the layer's compute (before, after).
#
# What a process had is said in a line that begins RESULT: the copies to memory of a
# layer's own, how many of them went to memory an earlier copy went to, in another stream
# than it, and began before that layer had computed or was to read; the forwards that
# differ from the model alone; the copies that began, and were done, before the layer
# ahead of them had computed; the median of the rounds, in the device's milliseconds;
# and of PyTorch alone, the layers read and the readings that differ from the weight.
# A process found something where a forward differs and the process recorded it whole,
# where a copy to memory an earlier copy went to began before that layer had computed,
# or where a reading differs. No copy to memory an earlier copy went to says nothing of
# the order. Lines that begin DENOMINATORS, at the end and wherever everything stops,
# count the processes of PyTorch alone by set, by whether the reading behind the copy
# was made and by whether they waited: how many were begun, ran whole and stalled, how
# many had a forward that differs, how many a reading that differs, the layers read and
# the readings that differ of each kind.
#
# EXPECT_TREE, EXPECT_SCRIPT and EXPECT_LIB are this tree's commit and the sha256 of the
# device script and of the installed native AIMDO library; EXPECT_REUSE, for sets R and S, the
# sha256 of their script; EXPECT_BASE and EXPECT_WAIT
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
# Exit 0: every process of the sets was begun, and something was found in the ones named
# last. 2: every process ran and none found anything. 3: nothing ran. 4: stopped. 5: a
# process of set Z that waits found something. 6: every process was begun, none found
# anything, and some of set Z, P, D, W, H, R or S stalled. 7: out of time. 8: a process stalled,
# and it was not of those sets, the device did not come back, or it was the second of
# its kind or arm.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TREE=$(cd "$HERE/.." && pwd)
PY=${1:?python} LOGS=${2:?directory for the logs} BASE_TREE=${3:?tree without the wait} WAIT_TREE=${4:?tree with the wait} SETS=${5:-ABC}
SCRIPT=$HERE/memory_reservations_concurrent_cuda.py
REUSE=$HERE/cublas_workspace_reuse_cuda.py RUN=$SCRIPT
START=$(date +%s)
ALL=570 EACH=60 WATCH=40 ROUNDS=12
# The milliseconds a sleep holds a layer back: what the lag's products take for a layer on an RTX 5070 Ti.
SLEEP=9.0
case $SETS in ''|*[!ABCZPDWHRS]*) echo "STOP: the sets are of A, B, C, Z, P, D, W, H, R and S"; exit 3 ;; esac
BASE_TREE=$(cd "$BASE_TREE" 2>/dev/null && pwd) && WAIT_TREE=$(cd "$WAIT_TREE" 2>/dev/null && pwd) || { echo "STOP: a tree of the library is not there"; exit 3; }
mkdir -p "$LOGS" && : > "$LOGS/denominators.txt" || exit 3
unset PYTHONHOME PYTHONPATH PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
export PYTHONDONTWRITEBYTECODE=1

used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
others() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | wc -l; }

LIB=$("$PY" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("dinkster_aimdo.control").origin).resolve().parent / "aimdo.so")') || exit 3
LIBSHA=$(sha256sum "$LIB" | cut -d' ' -f1)
SCRIPTSHA=$(sha256sum "$SCRIPT" | cut -d' ' -f1)
REUSESHA=$(sha256sum "$REUSE" | cut -d' ' -f1)
for each in "$TREE" "$BASE_TREE" "$WAIT_TREE"; do
    echo "tree $each $(git -C "$each" rev-parse HEAD) changed=[$(git -C "$each" status --short | tr '\n' ' ')]"
done
echo "script $SCRIPTSHA"
echo "script of sets R and S $REUSESHA"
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
case $SETS in *[RS]*)
    if [ "$REUSESHA" != "${EXPECT_REUSE:?}" ]; then
        echo "STOP: the script of sets R and S is not the one that was to run"; exit 3
    fi ;;
esac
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
    timeout -k 5 "$EACH" "$PY" -u "$RUN" --rounds "$ROUNDS" --watchdog "$WATCH" --markers "$LOGS/$name.markers.txt" "$@" 2>&1 | head -c 16777216 > "$LOGS/$name.txt"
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
        if [ "$RUN" = "$REUSE" ]; then
            echo "$name: what it had handed over: $(grep -c '^\["handed"' "$LOGS/$name.markers.txt" 2>/dev/null) trial(s); the last: $(grep '^\["handed"' "$LOGS/$name.markers.txt" 2>/dev/null | tail -1 | cut -c1-900)"
            [ -e "$LOGS/$name.markers.txt.stall" ] && cut -c1-900 "$LOGS/$name.markers.txt.stall" | head -24 | sed "s/^/$name: the device said: /"
        fi
        return 12
    fi
    return 0
}

# What the log of the process just run says. The arguments are the kind (torch, library,
# delays or reuse), the threads or jobs, what holds the layers back (sleep or products), and
# what the process was asked for: of PyTorch alone, own, drop, wait, read, the reading
# behind the copy, each 1 or 0, and what each thread does ahead of the barrier (0 nothing, 1 its first product, 2 asks for its
# handle); of the library, the tree; of the delay alone, where the
# threads are and how many delays each hands over; of the one thread of sets R and S, its condition, its trials, the sha256
# of its script and whether its trials have the hold. Returns 0 where the
# process ran what was checked and found nothing, 13 where it found something, 4 where
# all stops.
looked() {
    "$PY" - "$LOGS/denominators.txt" "$LOGS/$name.txt" "$SCRIPTSHA" "$LIB" "$LIBSHA" "$TORCH" "$code" "$name" "$@" <<'PYEOF'
import json, re, statistics, sys
tally, log, script, lib, libsha, torch, code, name, kind, count, by, *asked = sys.argv[1:]
WHENS, readings = ("source", "written", "before", "after"), None
ROUNDS, LAYERS, count = 12, 8, int(count)
every = [ROUNDS * LAYERS] * count
lines = open(log, errors="replace").read().splitlines()
ends = {"torch": "TWO_THREADS_ONE_DEVICE_TORCH_ONLY_", "delays": "TWO_THREADS_ONE_DEVICE_PRODUCTS_", "reuse": "ONE_THREAD_WORKSPACE_REUSE_"}.get(kind, "DISTINCT_MODELS_ONE_DEVICE_")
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
if kind == "reuse":
    condition, asked_trials, own, held = asked[0], int(asked[1]), asked[2], asked[3] == "hold"
    products, waits = condition != "no-product", condition == "wait"
    trials, before = report.get("trials"), report.get("ahead")
    ran = (identity.get("script_sha256") == own and report.get("torch") == torch and report.get("allocator") == "cudaMallocAsync" and report.get("way") == "one_thread"
           and report.get("condition") == condition and report.get("products") is products and report.get("wait") is waits and report.get("hold") is held
           and report.get("library_modules_in_the_process") == [])
    print(f"{name}: ran what was checked: {ran}; one thread, {report.get('condition')}, products {report.get('products')}, wait {report.get('wait')}, hold {report.get('hold')}; modules of the library in the process: "
          f"{report.get('library_modules_in_the_process')}; torch {report.get('torch')} {report.get('torch_commit')}; allocator {report.get('allocator')}; device {report.get('device')} {report.get('capability')}; "
          f"workspace {report.get('workspace_bytes')} bytes, block {report.get('block_bytes')} bytes, workspace caching in the environment {report.get('workspace_caching_in_the_environment')}; streams {report.get('streams')}")
    print(f"{name}: ahead of the trials: {json.dumps(before)[:400]}")
    NAMES = ["hold", "probe"] * held + ["products"] * products + ["allocation"] + ["wait"] * waits + ["copy", "reading_behind_copy", "join", "reading_before_compute"]
    COMPUTES = ["hold_done"] * held + ["first_product_done"] * products + ["products_done", "before"]
    MARKS = COMPUTES + ["copy_begun", "written"]

    def whole(number, trial):
        if not isinstance(trial, dict) or trial.get("number") != number:
            return False
        host, device, values, addresses = (trial.get(each) for each in ("host_ms", "device_ms", "values", "addresses"))
        if not all(isinstance(each, dict) for each in (host, device, values, addresses)):
            return False
        readings = [values.get(each) for each in ("written", "before", "block_bytes")]
        if sorted(device) != sorted(MARKS) or not all(isinstance(device[each], float) for each in MARKS):
            return False
        return (sorted(host) == sorted(NAMES) and all(isinstance(spans, list) and spans and all(isinstance(span, list) and len(span) == 2 and span[0] <= span[1] for span in spans) for spans in host.values())
                and len(host.get("products", [])) == ((2 if held else 1) if products else 0) and trial.get("products_had_returned_before_the_allocation_began") is (True if products else None)
                and device["copy_begun"] <= device["written"] <= device["before"] and all(device[one] <= device[other] for one, other in zip(COMPUTES, COMPUTES[1:]))
                and (isinstance(trial.get("hold_done_when_all_was_handed_over"), bool) if held else trial.get("hold_done_when_all_was_handed_over", 0) is None)
                and (isinstance(trial.get("first_product_done_when_all_was_handed_over"), bool) if products else trial.get("first_product_done_when_all_was_handed_over", 0) is None)
                and isinstance(trial.get("synchronizing_calls_warned_of"), list) and isinstance(trial.get("all_handed_over_ms"), float)
                and trial.get("copy_written_before_the_hold_was_done", 0) is ((device["written"] < device["hold_done"]) if held else None)
                and trial.get("copy_written_before_the_first_product_was_done", 0) is ((device["written"] < device["first_product_done"]) if products else None)
                and isinstance(addresses.get("block"), str) and (isinstance(addresses.get("probe"), str) if held else addresses.get("probe", 0) is None)
                and addresses.get("block_at_the_probes", 0) is ((addresses["probe"] == addresses["block"]) if held else None)
                and all(isinstance(each, dict) and isinstance(each.get("differ"), int) and each.get("read_as_not_a_number") != each.get("of") for each in readings)
                and values["written"].get("of") == values["before"].get("of") == 4096 and values["block_bytes"].get("of") == report.get("block_bytes") == 2 * 4096 * 4096
                and (isinstance(values.get("products_output_right"), bool) if products else values.get("products_output_right") is None))

    if held:
        warmed = (isinstance(before, dict) and isinstance(before.get("hold_ms"), float) and 10.0 <= before["hold_ms"] <= 200.0 and before.get("warm_copy_right") is True
                  and before.get("warm_product_right") is True and isinstance(before.get("allocator_check"), dict) and isinstance(before["allocator_check"].get("gave_back_what_was_just_given_back"), bool))
    else:
        warmed = "ahead" in report and before is None
    done = isinstance(trials, list) and len(trials) == asked_trials == report.get("trials_asked") and all(whole(number, trial) for number, trial in enumerate(trials)) and warmed
    ended = code == "0" and "error" not in report and lines[last].startswith(ends + "DONE ")
    if not (ran and done and ended):
        print(f"{name}: did what it was asked to and reported it whole: {done}; ended well: {ended}")
        sys.exit(4)
    differ = [trial["number"] for trial in trials if trial["values"]["before"]["differ"] or trial["values"]["block_bytes"]["differ"]]
    if lines[last] != ends + f"DONE trials {len(trials)}, the block differs in {differ}":
        print(f"{name}: the last line and the report do not agree on the trials that differ")
        sys.exit(4)
    for trial in trials:
        device, values, host = trial["device_ms"], trial["values"], trial["host_ms"]
        said = lambda each: f"{each['differ']}" + (f" [{each['first']}-{each['last']}, {each['read_as_zero']} zero, {each['read_as_not_a_number']} not a number]" if each["differ"] else "")
        print(f"{name}: trial {trial['number']}: on the host: " + (f"products {host['products'][0][0]:.3f}-{host['products'][-1][1]:.3f} ms, " if products else "") + f"allocation {host['allocation'][0][0]:.3f}-{host['allocation'][0][1]:.3f} ms, "
              f"copy handed over {host['copy'][0][0]:.3f} ms, all handed over {trial['all_handed_over_ms']:.3f} ms with the hold done {trial['hold_done_when_all_was_handed_over']} and the first product done "
              f"{trial['first_product_done_when_all_was_handed_over']}, warned of {trial['synchronizing_calls_warned_of']}; "
              f"on the device: copy begun {device['copy_begun']:.3f}, written {device['written']:.3f}, " + (f"hold done {device['hold_done']:.3f}, " if held else "") + (f"first product done {device['first_product_done']:.3f}, " if products else "")
              + f"products done {device['products_done']:.3f}, before {device['before']:.3f} ms; "
              f"probe {trial['addresses']['probe']}, block {trial['addresses']['block']}; differ: written {said(values['written'])}, before {said(values['before'])}, the block's bytes {said(values['block_bytes'])}")
    # Handed over whole ahead of the device: the hold not done, or with no hold the first product not done, and nothing warned of.
    ahead_of = "hold_done_when_all_was_handed_over" if held else "first_product_done_when_all_was_handed_over"
    intended = [trial for trial in trials if not trial[ahead_of] and not trial["synchronizing_calls_warned_of"]]
    at_probe = [trial for trial in trials if trial["addresses"]["block_at_the_probes"]]
    copy_first = [trial for trial in trials if trial["copy_written_before_the_hold_was_done" if held else "copy_written_before_the_first_product_was_done"]]
    output_wrong = [trial["number"] for trial in trials if trial["values"]["products_output_right"] is False]
    print(f"RESULT {name}: {condition}: trials {len(trials)}; handed over whole ahead of the device and nothing warned of {len(intended)}; the block at the probe's address {len(at_probe)}; "
          f"the copy written before the {'hold' if held else 'first product'} was done {len(copy_first)}; the block differs in {differ}; the products' output is not the product in {output_wrong}; "
          + (f"the hold {before['hold_ms']:.3f} ms; the allocator gave back what was just given back: {before['allocator_check']['gave_back_what_was_just_given_back']}" if held else "no hold and nothing done ahead"))
    with open(tally, "a") as out:
        out.write(json.dumps({"name": name, "whole": True, "trials": len(trials), "intended": len(intended), "at_probe": len(at_probe), "copy_first": len(copy_first), "differ": len(differ),
                              "first_differs": 0 in differ, "written_differ": sum(bool(trial["values"]["written"]["differ"]) for trial in trials), "output_wrong": len(output_wrong)}) + "\n")
    sys.exit(13 if differ or output_wrong else 0)
if kind == "delays":
    way, each = asked[0], int(asked[1])
    streams, delays, products = report.get("streams"), report.get("delays"), report.get("products")
    ran = (identity.get("script_sha256") == script and report.get("torch") == torch and report.get("allocator") == "cudaMallocAsync"
           and report.get("way") == "delays_alone" and report.get("arrangement") == way and report.get("by") == by and report.get("threads") == count
           and identity.get("library_modules_outside_this_tree") == [] and identity.get("native_libraries") == {} and report.get("library_modules_in_the_process") == [])
    print(f"{name}: ran what was checked: {ran}; the delay alone, threads {report.get('threads')}, {report.get('arrangement')}, by {report.get('by')}; "
          f"modules of the library in the process: {report.get('library_modules_in_the_process')}; native AIMDO libraries: {identity.get('native_libraries')}; "
          f"torch {report.get('torch')}; allocator {report.get('allocator')}; device {report.get('device')}")
    if not all(isinstance(part, dict) for part in (streams, overlap, delays, trace)):
        print(f"{name}: the report has no streams, overlap, delays or trace")
        sys.exit(4)
    # The device's own ids of the streams: the default one, the ones made, and the ones each thread was in at its delays.
    usual, made, ran_in = streams.get("default"), streams.get("made"), streams.get("ran_in")
    placed = (isinstance(usual, str) and isinstance(made, list) and all(isinstance(one, str) for one in made) and len(set(made)) == len(made) and usual not in made
              and ran_in == {"shared": [made, made], "own": [made[:1], made[1:]], "default": [[usual], [usual]]}.get(way) and len(made) == {"shared": 1, "own": 2, "default": 0}.get(way))
    print(f"{name}: streams: the default one {usual}, made {made}, each thread was in {ran_in}; as {way} asks: {placed}")
    done = overlap.get("delays_each_thread_handed_over") == [each] * count and overlap.get("errors_the_threads_ended_by") == [] and trace.get("errors") == []
    times = delays.get("ms")
    timed = (delays.get("by") == by and isinstance(times, list) and len(times) == count
             and all(isinstance(one, dict) and all(isinstance(one.get(part), float) for part in ("least", "median", "most")) for one in times))
    print(f"{name}: delays each thread handed over {overlap.get('delays_each_thread_handed_over')}; errors the threads ended by {overlap.get('errors_the_threads_ended_by')}; "
          f"trace errors {trace.get('errors')}; the delays: {json.dumps(delays)[:800]}")
    print(f"{name}: products: {json.dumps(products)[:2500]}")
    if by == "products":
        repeats = delays.get("repeats")
        valued = (isinstance(products, dict) and isinstance(repeats, int) and isinstance(products.get("want"), float) and isinstance(products.get("with_another_value"), list)
                  and len(products["with_another_value"]) == count and all(isinstance(one, int) for one in products["with_another_value"])
                  and isinstance(products.get("checked"), list) and len(products["checked"]) == count and all(isinstance(one, int) for one in products["checked"])
                  and isinstance(products.get("the_first_of_them"), list) and isinstance(products.get("outputs_right_at_the_end"), list))
        other = products["with_another_value"] if valued else None
        # Every product was looked at, but for those told as having another value because they were not.
        valued = valued and all(each * repeats - wrong <= checked <= each * repeats for checked, wrong in zip(products["checked"], other))
    else:
        valued, other = products is None, [0] * count
    if not (ran and placed and done and timed and valued):
        print(f"{name}: in the streams asked for: {placed}; handed over every delay: {done}; delays timed: {timed}; products looked at: {valued}")
        sys.exit(4)
    looked_for = next((f"AssertionError: {wrong} products of the {whose} thread have another value than {products['want']}" for wrong, whose in zip(other, ("first", "second")) if wrong), None)
    passed = lines[last] == ends + "PASS" and "error" not in report
    if looked_for is None and not (code == "0" and passed and (products is None or products["outputs_right_at_the_end"] == [True] * count)):
        print(f"{name}: no product has another value, and the process did not end well")
        sys.exit(4)
    if looked_for is not None and not (code == "1" and report.get("error") == looked_for and lines[last] == ends + "FAILED " + looked_for and any(products["the_first_of_them"])):
        print(f"{name}: a product has another value, and the exit status, the error and what was recorded of it do not agree or are not whole")
        sys.exit(4)
    medians = [one["median"] for one in times]
    print(f"RESULT {name}: threads in {ran_in}; delays handed over {overlap['delays_each_thread_handed_over']}; products with another value {other if by == 'products' else 'none made'}; "
          f"median delay {' and '.join(f'{one:.3f}' for one in medians)} ms; {overlap.get('seconds'):.3f} s")
    with open(tally, "a") as out:
        out.write(json.dumps({"name": name, "whole": True, "wrong": sum(other), "delays": sum(overlap["delays_each_thread_handed_over"]), "median_ms": statistics.median(medians)}) + "\n")
    sys.exit(13 if looked_for is not None else 0)
if not isinstance(trace, dict) or not isinstance(overlap, dict):
    print(f"{name}: no overlap or no trace in the report")
    sys.exit(4)
differing = overlap.get("forwards_that_differ_from_the_model_alone")
held, again, ahead, rounds = trace.get("lag"), trace.get("given_again"), trace.get("ahead"), trace.get("rounds_ms")
same = identity.get("script_sha256") == script and report.get("torch") == torch and report.get("allocator") == "cudaMallocAsync"
if kind == "torch":
    own, drop, wait, read, behind = (each == "1" for each in asked[:5])
    first, handle = asked[5] == "1", asked[5] == "2"
    WHOSE, who = ("first", "second")[:count], "thread"
    ran = (same and report.get("way") == "torch_only" and report.get("threads") == count and identity.get("library_modules_outside_this_tree") == []
           and identity.get("native_libraries") == {} and report.get("library_modules_in_the_process") == []
           and [report.get(each) for each in ("own_memory", "drop", "wait", "read_back", "read_behind_copy", "first_products_ahead", "first_handles_ahead")] == [own, drop, wait, read, behind, first, handle])
    print(f"{name}: ran what was checked: {ran}; threads {report.get('threads')}; own memory {report.get('own_memory')}, drop {report.get('drop')}, wait {report.get('wait')}, "
          f"read back {report.get('read_back')}, behind the copy {report.get('read_behind_copy')}, first products ahead {report.get('first_products_ahead')}, first handles ahead {report.get('first_handles_ahead')}; modules of the library in the process: {report.get('library_modules_in_the_process')}; "
          f"native AIMDO libraries: {identity.get('native_libraries')}; torch {report.get('torch')}; allocator {report.get('allocator')}; device {report.get('device')}")
    took, errors = overlap.get("layers_that_took_memory_of_their_own"), overlap.get("errors_the_threads_ended_by")
    back, copies, reference = trace.get("rows_read_back"), trace.get("copies"), report.get("reference")
    rows = sum(took) if read and isinstance(took, list) else 0
    # The model alone is one: its weights read back as the host has them, and the forwards through scratch equal it.
    referred = (isinstance(reference, dict) and reference.get("way") == "resident" and reference.get("weights_read_back_as_the_host_has_them") == [True, True]
                and reference.get("forwards_through_scratch_ahead_of_the_overlap_that_differ_from_it") == [])
    # Every layer on memory of its own was read at each of the places asked for, and has its line.
    readings = back.get("readings") if isinstance(back, dict) else None
    read_whole = (isinstance(readings, dict) and all(isinstance(readings.get(when), dict) and readings[when].get("made") == (rows if behind or when != "written" else 0)
                                                     and isinstance(readings[when].get("differ"), int) for when in WHENS)
                  and isinstance(back.get("lines"), list) and len(back["lines"]) == rows and isinstance(back.get("stream_ids"), dict)
                  and isinstance(back.get("differ_from_the_weight"), list)
                  and len(back["differ_from_the_weight"]) == min(64, sum(readings[when]["differ"] for when in WHENS)))
    done = (overlap.get("forwards_each_thread_gave") == [ROUNDS] * count and overlap.get("layers_left") == every and (not own or took == every)
            and trace.get("not_whole") == 0 and isinstance(copies, list) and len(copies) == sum(every) and isinstance(trace.get("order"), dict)
            and isinstance(trace.get("layers"), list) and isinstance(back, dict) and back.get("layers") == rows and read_whole and referred)
    # Each thread's first product of the process: made ahead of the barrier where asked, each before the first delay of any round.
    firsts = report.get("first_products")
    made_ahead, delays_begun = (firsts.get("made_ahead"), firsts.get("first_delay_of_the_rounds_begun_ms")) if isinstance(firsts, dict) else (None, None)
    done = (done and isinstance(made_ahead, list) and isinstance(delays_begun, list) and len(delays_begun) == count and all(isinstance(each, float) for each in delays_begun)
            and [each.get("thread") if isinstance(each, dict) else None for each in made_ahead] == (list(("first", "second")[:count]) if first else [])
            and all(isinstance(each.get("begun_ms"), float) and isinstance(each.get("done_ms"), float) and each["begun_ms"] < each["done_ms"] < min(delays_begun) for each in made_ahead)
            and firsts.get("the_delays_output_is_the_product_at_the_end") in ((True,) if by == "products" else (None,)))
    print(f"{name}: each thread's first product: {json.dumps(firsts)[:800]}")
    # Each thread's handle asked for ahead of the barrier where asked: one each, not one for both, in the stream that computes, before the first delay of any round.
    handles = report.get("first_handles", {}).get("asked_for_ahead") if isinstance(report.get("first_handles"), dict) else None
    computes = back.get("stream_ids", {}).get("computes") if isinstance(back, dict) and isinstance(back.get("stream_ids"), dict) else None
    done = (done and isinstance(handles, list) and isinstance(delays_begun, list) and all(isinstance(each, float) for each in delays_begun)
            and [each.get("thread") if isinstance(each, dict) else None for each in handles] == (list(("first", "second")[:count]) if handle else [])
            and all(isinstance(each.get("begun_ms"), float) and isinstance(each.get("done_ms"), float) and each["begun_ms"] < each["done_ms"] < min(delays_begun)
                    and isinstance(each.get("host_ms"), float) and each["host_ms"] >= 0 and isinstance(each.get("handle"), str) and each["handle"].startswith("0x")
                    and int(each["handle"], 16) != 0 and each.get("device") == 0 and [each.get("stream")] == computes for each in handles)
            and len({each["handle"] for each in handles}) == len(handles))
    print(f"{name}: each thread's handle asked for ahead: {json.dumps(report.get('first_handles'))[:800]}")
    lagged = isinstance(held, dict) and held.get("way") == "all" and held.get("by") == by and held.get("layers") == every and isinstance(held.get("ms"), dict)
    print(f"{name}: forwards each thread gave {overlap.get('forwards_each_thread_gave')}; layers left {overlap.get('layers_left')}; layers that took memory of their own {took}; "
          f"the device's order: {json.dumps(trace.get('order'))[:1500]}")
    print(f"{name}: the model alone: {json.dumps(reference)[:1500]}")
    print(f"{name}: rows read back: {json.dumps({part: value for part, value in back.items() if part != 'lines'} if isinstance(back, dict) else back)[:6000]}")
    if read_whole:
        # The lines of the layers a reading differs for, and the first two of the process.
        said = [line for index, line in enumerate(back["lines"]) if index < 2 or any(each not in ("ok", "none") for each in line.split()[6:10])]
        print(f"{name}: rows as read, {back.get('lines_are')}: {json.dumps(said[:18])}")
    print(f"{name}: layers that differ from the same layer of the model alone: {json.dumps(trace.get('layers'))[:6000]}")
    told = {(each.get("thread"), each.get("round")) for each in trace.get("layers") or [] if each.get("layers_that_differ") and isinstance(each.get("the_first_of_them"), dict)}
else:
    tree = asked[0]
    WHOSE, who = ("first",), "job"
    ran = (same and identity.get("library_tree") == tree and identity.get("library_modules_outside_this_tree") == [] and identity.get("native_libraries") == {lib: libsha}
           and report.get("one_job") is True and report.get("scratch_held") is True and report.get("traced") is True
           and report.get("lag") == "all")
    print(f"{name}: ran what was checked: {ran}; library {identity.get('library_tree')}; scratch held {report.get('scratch_held')}; lag {report.get('lag')}; "
          f"one job {report.get('one_job')}; torch {report.get('torch')}; allocator {report.get('allocator')}; device {report.get('device')}")
    jobs, errors = trace.get("jobs"), overlap.get("errors_the_jobs_ended_by")
    to = jobs[0].get("weights_copied_to") if isinstance(jobs, list) and len(jobs) == 1 and isinstance(jobs[0], dict) else None
    done = (overlap.get("forwards_each_job_gave") == [ROUNDS] and to == {"private memory": ROUNDS * LAYERS}
            and jobs[0].get("layers_left") == ROUNDS * LAYERS and isinstance(trace.get("wrong"), list) and isinstance(trace.get("memory_written_again"), dict))
    lagged = isinstance(held, dict) and held.get("way") == "all" and held.get("by") == by and held.get("layers") == [ROUNDS * LAYERS, 0] and isinstance(held.get("ms"), dict)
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
    print(f"{name}: did what it was asked to, with a model alone that is one: {done}; held back as asked: {lagged}; report and trace whole: {whole}")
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
differ = {when: readings[when]["differ"] for when in WHENS} if kind == "torch" else {}
print(f"RESULT {name}: copies to memory of a layer's own {again[counts[0]]}, of them to memory an earlier copy went to {again[counts[1]]} "
      f"({again[counts[2]]} in another stream), begun before that layer had computed {again[counts[3]]}, before it was to read {again[counts[4]]}; "
      f"forwards that differ {json.dumps(wrong)}; of {ahead['layers_with_a_layer_before_them']} layers with a layer ahead, copies begun before it had computed "
      f"{ahead['copies_begun_before_that_layer_had_computed']}, done before {ahead['copies_done_before_that_layer_had_computed']}; "
      f"median round {statistics.median(rounds.values()):.3f} ms, least {min(rounds.values()):.3f}, most {max(rounds.values()):.3f}"
      + (f"; layers read {rows}, readings that differ: " + ", ".join(f"{when} {differ[when]}" for when in WHENS) if kind == "torch" else ""))
if kind == "torch":
    with open(tally, "a") as out:
        out.write(json.dumps({"name": name, "whole": True, "forward_differs": looked_for is not None, "layers_read": rows, "differ": differ,
                              "own": again[counts[0]], "again": again[counts[1]], "early": again[counts[3]]}) + "\n")
sys.exit(13 if looked_for is not None or again[counts[3]] or any(differ.values()) else 0)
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

# The processes of PyTorch alone so far, by set, by whether the reading behind the copy
# was made and by whether they waited.
counted() {
    "$PY" - "$LOGS/denominators.txt" <<'PYEOF'
import json, sys
every, WHENS = {}, ("source", "written", "before", "after")
for line in open(sys.argv[1]):
    each = json.loads(line)
    every.setdefault(each["name"], {}).update(each)
cells = {}
for each in every.values():
    cells.setdefault(each["cell"], []).append(each)
for cell, mine in cells.items():
    whole = [each for each in mine if each.get("whole")]
    said = lambda which: f"{len(which)} [{' '.join(each['name'] for each in which)}]"
    head = f"DENOMINATORS {cell}: begun {len(mine)}, whole {len(whole)}, stalled {said([each for each in mine if each.get('stalled')])}, "
    if mine[0]["kind"] == "reuse":
        print(head + f"with a trial whose block differs {said([each for each in whole if each['differ']])}, the first trial among them {said([each for each in whole if each['first_differs']])}; "
              f"trials {sum(each['trials'] for each in whole)}, handed over whole ahead of the device and nothing warned of {sum(each['intended'] for each in whole)}, "
              f"the block at the probe's address {sum(each['at_probe'] for each in whole)}, the copy written before the hold, or with no hold the first product, was done {sum(each['copy_first'] for each in whole)}, "
              f"the block differs {sum(each['differ'] for each in whole)}, the reading behind the copy differs {sum(each['written_differ'] for each in whole)}, the products' output not the product {sum(each['output_wrong'] for each in whole)}")
        continue
    if mine[0]["kind"] == "delays":
        print(head + f"with a product of another value {said([each for each in whole if each['wrong']])}; {sum(each['delays'] for each in whole)} delays handed over, "
              f"median delay {' '.join(format(each['median_ms'], '.3f') for each in whole)} ms")
        continue
    print(head + f"with a forward that differs {said([each for each in whole if each['forward_differs']])}, "
          f"with a reading that differs {said([each for each in whole if any(each['differ'].values())])}; "
          f"{sum(each['layers_read'] for each in whole)} layers read, readings that differ: " + ", ".join(f"{when} {sum(each['differ'][when] for each in whole)}" for when in WHENS)
          + f"; {sum(each['own'] for each in whole)} copies to memory of a layer's own, {sum(each['again'] for each in whole)} to memory an earlier copy went to, "
          f"{sum(each['early'] for each in whole)} begun before that layer had computed")
PYEOF
}

# The lines of the driver in the kernel log since this began.
kernel() { journalctl -k --since "@$START" --no-pager -q -g 'NVRM|Xid' 2>/dev/null | wc -l; }

# Whether the device came back after the process of that name stalled: said, and returned.
PROBE='import time, torch; began = time.perf_counter(); made = torch.ones(1024, 1024, device="cuda"); total = float((made @ made).sum()); torch.cuda.synchronize(); assert total == 1024.0 ** 3, total; print(f"DEVICE-RESPONSIVE {time.perf_counter() - began:.3f} s")'
recovered() {
    local left users memory says after lines
    left=$(pgrep -f -- "$LOGS/$1.markers.txt" | wc -l)
    users=$(others) memory=$(used)
    says=$(timeout -k 5 30 "$PY" -c "$PROBE" probe 2>&1 | tail -1 | tr -cd '\11\40-\176' | cut -c1-200)
    sleep 1
    after="$(others) process(es) computing and $(used) MiB in use"
    lines=$(kernel)
    echo "$1: after the stall: processes of it left $left; computing on the device $users; $memory MiB in use ($BASE before); a fresh process says: $says; after it $after; lines of the driver in the kernel log $lines"
    [ "$left" = 0 ] && [ "$users" = 0 ] && [ "$memory" -le $(( BASE + 64 )) ] && [ "$lines" = 0 ] && [ "$(others)" = 0 ] && [ "$(used)" -le $(( BASE + 64 )) ] || return 1
    case $says in DEVICE-RESPONSIVE*) return 0 ;; esac
    return 1
}

FOUND="" STALLED="" RAN=0 GOES_ON=0 ARM=""
ended() { counted; echo "$1, $RAN processes, $( [ -n "$STALLED" ] && echo "stalled [${STALLED# }], " )something found in [${FOUND# }], $(( $(date +%s) - START )) s"; exit "$2"; }
# One process by its name, then the checker's arguments after --, then the device script's.
step() {
    [ $(( ALL - ($(date +%s) - START) )) -lt "$EACH" ] && ended "OUT-OF-TIME before $1" 7
    RAN=$(( RAN + 1 ))
    local mine=$1 check=() arm second cell="" most=2
    shift
    while [ "$1" != -- ]; do check+=("$1"); shift; done
    shift
    # The arm a stall is counted in, and the cell the process is counted in.
    case ${check[0]} in
        torch)
            if [ "${mine:0:1}" = w ]; then
                arm=first_${check[8]} second="the second $( [ "${check[8]}" = 1 ] && echo "with the first products made ahead" || echo unchanged )"
                cell="set W, $( [ "${check[8]}" = 1 ] && echo "first products made ahead" || echo unchanged )"
            elif [ "${mine:0:1}" = h ]; then
                arm=handle_${check[8]} second="the second $( [ "${check[8]}" = 2 ] && echo "with the handles asked for ahead" || echo unchanged )"
                cell="set H, $( [ "${check[8]}" = 2 ] && echo "handles asked for ahead" || echo unchanged )"
            else
                arm=wait_${check[5]} second="the second that $( [ "${check[5]}" = 1 ] && echo waits || echo "does not wait" )"
                cell="set $(echo "${mine:0:1}" | tr a-z A-Z), reading behind the copy $( [ "${check[7]}" = 1 ] && echo made || echo "left out" ), $( [ "${check[5]}" = 1 ] && echo with || echo without ) the wait"
            fi ;;
        delays) arm=${mine:0:1}_$ARM second="the second of the arm $ARM" cell="set $(echo "${mine:0:1}" | tr a-z A-Z), arm $ARM" ;;
        reuse)
            arm=${mine:0:1}_${check[3]//-/_} second="the second of the condition ${check[3]}" cell="set $(echo "${mine:0:1}" | tr a-z A-Z), ${check[3]}"
            # Set S's processes that do not wait are where a stall is expected: each of the three may stall.
            if [ "${mine:0:1}" = s ] && [ "${check[3]}" = no-wait ]; then most=4; elif [ "${mine:0:1}" = s ]; then most=1 second="a control of set S"; fi ;;
        *) arm=library second="the second of the library" ;;
    esac
    [ -n "$cell" ] && echo "{\"name\": \"$mine\", \"kind\": \"${check[0]}\", \"cell\": \"$cell\"}" >> "$LOGS/denominators.txt"
    if ! ran "$mine" "$@"; then
        [ -n "$cell" ] && echo "{\"name\": \"$mine\", \"stalled\": true}" >> "$LOGS/denominators.txt"
        [ "$GOES_ON" = 1 ] || ended "STALLED $mine" 8
        STALLED="$STALLED $mine"
        recovered "$mine" || ended "STALLED $mine, and the device did not come back" 8
        eval "STALLS_$arm=\$(( \${STALLS_$arm:-0} + 1 ))"
        [ "$(eval "echo \$STALLS_$arm")" -ge "$most" ] && ended "STALLED $mine, $second" 8
        echo "WENT-ON after $mine stalled: the device came back"
        return 0
    fi
    looked "${check[@]}"
    told=$?
    [ "$told" = 4 ] && ended "STOPPED at $mine" 4
    [ "$told" != 0 ] && FOUND="$FOUND $mine"
    if [ "$GOES_ON" = 1 ] && [ "$(kernel)" != 0 ]; then
        echo "STOP: the kernel log has lines of the driver since this began"; journalctl -k --since "@$START" --no-pager -q -g 'NVRM|Xid' 2>/dev/null | tail -5 | cut -c1-300
        ended "STOPPED at $mine" 4
    fi
    return 0
}
library() { step "$1" library 1 sleep "$2" -- --library "$2" --streaming --one-job --scratch-held --trace --lag all --lag-by sleep --lag-ms "$SLEEP"; }
case $SETS in *B*)
    library b-1-base-held-lag "$BASE_TREE"
    library b-2-wait-held-lag "$WAIT_TREE" ;;
esac
case $SETS in *A*)
    step a-1-torch-drop torch 1 sleep 1 1 0 0 0 0 -- --torch-only --one-thread --own-memory --drop --lag-by sleep --lag-ms "$SLEEP"
    step a-2-torch-drop-wait torch 1 sleep 1 1 1 0 0 0 -- --torch-only --one-thread --own-memory --drop --wait --lag-by sleep --lag-ms "$SLEEP" ;;
esac
case $SETS in *C*)
    step c-1-torch-read-back torch 2 products 0 0 0 1 1 0 -- --torch-only --read-back
    step c-2-torch-read-back-wait torch 2 products 0 0 1 1 1 0 -- --torch-only --read-back --wait ;;
esac
case $SETS in *Z*)
    if [ "$(journalctl -k -n 1 --no-pager -q 2>/dev/null | wc -l)" = 0 ]; then
        echo "STOP: the kernel log cannot be read, so a line of the driver would not be seen"; ended "STOPPED before set Z" 4
    fi
    GOES_ON=1
    for pair in 01 02 03 04 05 06 07 08 09 10; do
        number=$(( 10#$pair ))
        if [ $(( number % 2 )) = 1 ]; then reading=behind behind=1 leaves=(); else reading=plain behind=0 leaves=(--no-written); fi
        case $number in 1|4|5|8|9) order="0 1" ;; *) order="1 0" ;; esac
        for waits in $order; do
            if [ "$waits" = 1 ]; then
                step "z-$pair-$reading-wait" torch 2 products 0 0 1 1 "$behind" 0 -- --torch-only --read-back "${leaves[@]}" --wait
            else
                step "z-$pair-$reading-no-wait" torch 2 products 0 0 0 1 "$behind" 0 -- --torch-only --read-back "${leaves[@]}"
            fi
        done
        case " $FOUND " in *" z-$pair-$reading-wait "*) ended "WAITED-AND-FOUND at z-$pair-$reading-wait" 5 ;; esac
    done
    GOES_ON=0
    echo "set Z: lines of the driver in the kernel log since this began: $(kernel)" ;;
esac
# The processes of a set of the delay alone: the set's letter, then for each round its
# number and its arms in order.
delays() {
    local letter=$1 prefix round number
    shift
    prefix=$(echo "$letter" | tr A-Z a-z)
    if [ "$(journalctl -k -n 1 --no-pager -q 2>/dev/null | wc -l)" = 0 ]; then
        echo "STOP: the kernel log cannot be read, so a line of the driver would not be seen"; ended "STOPPED before set $letter" 4
    fi
    GOES_ON=1 ROUNDS=48
    for round in "$@"; do
        set -- $round
        number=$1
        shift
        for ARM in "$@"; do
            case $ARM in
                sleep) step "$prefix-$number-sleep" delays 2 sleep shared $(( ROUNDS * 8 )) -- --torch-only --products shared --lag-by sleep --lag-ms "$SLEEP" ;;
                *) step "$prefix-$number-$ARM" delays 2 products "$ARM" $(( ROUNDS * 8 )) -- --torch-only --products "$ARM" ;;
            esac
        done
    done
    GOES_ON=0 ROUNDS=12 ARM=""
    echo "set $letter: lines of the driver in the kernel log since this began: $(kernel)"
}
case $SETS in *P*) delays P "1 shared own sleep" "2 own sleep shared" "3 sleep shared own" "4 shared sleep own" "5 own shared sleep" ;; esac
# Ten pairs of set C's process that does not wait, unchanged against the same with each
# thread doing something ahead of the barrier: the set's letter, the prefix of its names,
# the name of the other arm, what the checker is told the threads do ahead, and the flag.
pairs() {
    local letter=$1 prefix=$2 other=$3 does=$4 flag=$5 pair order changed
    if [ "$(journalctl -k -n 1 --no-pager -q 2>/dev/null | wc -l)" = 0 ]; then
        echo "STOP: the kernel log cannot be read, so a line of the driver would not be seen"; ended "STOPPED before set $letter" 4
    fi
    GOES_ON=1
    for pair in 01 02 03 04 05 06 07 08 09 10; do
        if [ $(( 10#$pair % 2 )) = 1 ]; then order="0 1"; else order="1 0"; fi
        for changed in $order; do
            if [ "$changed" = 1 ]; then
                step "$prefix-$pair-$other" torch 2 products 0 0 0 1 1 "$does" -- --torch-only --read-back "$flag"
            else
                step "$prefix-$pair-unchanged" torch 2 products 0 0 0 1 1 0 -- --torch-only --read-back
            fi
        done
    done
    GOES_ON=0
    echo "set $letter: lines of the driver in the kernel log since this began: $(kernel)"
}
case $SETS in *W*) pairs W w first-product 1 --first-product ;; esac
case $SETS in *H*) pairs H h first-handle 2 --first-handle ;; esac
# A process of the one-thread script: the prefix of its name, its round, its condition, whether its trials have the hold, and the flag for that.
reused() {
    local prefix=$1 round=$2 each=$3 held=$4 flag=("${@:5}")
    case $each in
        no-wait) step "$prefix-$round-no-wait" reuse 1 products no-wait "$ROUNDS" "$REUSESHA" "$held" -- "${flag[@]}" ;;
        wait) step "$prefix-$round-wait" reuse 1 products wait "$ROUNDS" "$REUSESHA" "$held" -- "${flag[@]}" --wait ;;
        *) step "$prefix-$round-no-product" reuse 1 none no-product "$ROUNDS" "$REUSESHA" "$held" -- "${flag[@]}" --no-product ;;
    esac
}
# A set of the one-thread script: its letter, its rounds, whether its trials have the hold, and the flag for that. With the
# hold a round is the three conditions, the first of a round each in turn; without it the controls of every round come first.
reuse() {
    local letter=$1 rounds=$2 held=$3 prefix round order each flag=("${@:4}")
    prefix=$(echo "$letter" | tr A-Z a-z)
    if [ "$(journalctl -k -n 1 --no-pager -q 2>/dev/null | wc -l)" = 0 ]; then
        echo "STOP: the kernel log cannot be read, so a line of the driver would not be seen"; ended "STOPPED before set $letter" 4
    fi
    GOES_ON=1 ROUNDS=4 RUN=$REUSE
    if [ "$held" = hold ]; then
        for round in $rounds; do
            case $(( round % 3 )) in 1) order="no-wait wait no-product" ;; 2) order="wait no-product no-wait" ;; *) order="no-product no-wait wait" ;; esac
            for each in $order; do reused "$prefix" "$round" "$each" "$held" "${flag[@]}"; done
        done
    else
        for round in $rounds; do
            for each in wait no-product; do reused "$prefix" "$round" "$each" "$held" "${flag[@]}"; done
        done
        for round in $rounds; do reused "$prefix" "$round" no-wait "$held" "${flag[@]}"; done
    fi
    GOES_ON=0 ROUNDS=12 RUN=$SCRIPT
    echo "set $letter: lines of the driver in the kernel log since this began: $(kernel)"
}
case $SETS in *R*) reuse R "1 2 3 4 5" hold ;; esac
case $SETS in *S*)
    if [ "${STALLS_r_wait:-0}" != 0 ] || [ "${STALLS_r_no_product:-0}" != 0 ]; then
        echo "set S is not begun: a process of set R that waits, or that hands over no product, stalled"
    else
        reuse S "1 2 3" no-hold --no-hold
    fi ;;
esac
case $SETS in *D*) delays D "1 default shared" "2 shared default" "3 default shared" "4 shared default" "5 default shared" ;; esac
counted
echo "PRIVATE-ORDER sets $SETS, $RAN processes, $( [ -n "$STALLED" ] && echo "stalled [${STALLED# }]" || echo "none stalled" ), something found in [${FOUND# }], $(( $(date +%s) - START )) s"
[ -n "$FOUND" ] && exit 0
[ -n "$STALLED" ] && exit 6
exit 2
