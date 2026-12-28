#!/bin/bash
# Trials of tests-unit/load_cache_first_cuda.py against trees of this library, one
# process each, alone on the one visible CUDA device:
#
#   tests-unit/load_cache_first_cuda.sh <python with PyTorch> <native Aimdo checkout> \
#       <directory for the logs> <tree> [<tree> ...]
#
# TRIALS is the trials to run against every tree, as "<resident> <case>" separated by
# commas; every trial by default. EXPECT_TREES is the commits the trees must be at, in
# their order, and EXPECT_NATIVE the commit whose sources the native checkout must have
# outside tests/. Stops before the first trial where a tree or the native checkout is
# not that or has changes, at the first trial that does not exit 0, at a device that
# another process uses or that did not get its memory back, and before a trial that
# could end later than LIMIT seconds (480) after the start. A log is cut at 256 KiB.
# trials.jsonl in the directory gets each trial's line.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$1
NATIVE=$(cd "$2" && pwd)
LOGS=$3
shift 3
TREES=()
for tree in "$@"; do TREES+=("$(cd "$tree" && pwd)"); done
TRIALS=${TRIALS:-pool fit,pool partial,pooldyn partial,vbar fit,vbar partial,ondemand fit}
LIMIT=${LIMIT:-480}
START=$(date +%s)
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 PYTORCH_ALLOC_CONF=backend:cudaMallocAsync
export CACHE_FIRST_LIB_SHA256=$(sha256sum "$NATIVE/dinkster_aimdo/aimdo.so" | cut -d' ' -f1)
[ "$CACHE_FIRST_LIB_SHA256" = "86da530346f1cb9c934556911b957c1ce43cca05500cf3d5f31552f2a1fc45cd" ] || {
    echo "STOP: not the exact hosted native candidate"; exit 3;
}
mkdir -p "$LOGS" && : > "$LOGS/trials.jsonl" || exit 3
[ "${#TREES[@]}" -gt 0 ] || { echo "STOP: no tree to measure"; exit 3; }

used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
others() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | wc -l; }
at() { git -C "$1" rev-parse HEAD; }
changed() { git -C "$1" status --short | tr '\n' ' '; }

echo "harness $(at "$HERE/..") changed=[$(changed "$HERE/..")] trials=[$TRIALS]"
read -r -a EXPECTED <<< "${EXPECT_TREES:-}"
for index in "${!TREES[@]}"; do
    tree=${TREES[$index]}
    echo "tree $tree $(at "$tree") changed=[$(changed "$tree")]"
    if [ -n "$(changed "$tree")" ]; then
        echo "STOP: a tree has changes"; exit 3
    fi
    if [ -n "${EXPECT_TREES:-}" ] && [ "$(at "$tree")" != "${EXPECTED[$index]:-none}" ]; then
        echo "STOP: a tree is not at the commit that was to be measured"; exit 3
    fi
done
echo "native $NATIVE $(at "$NATIVE") changed=[$(changed "$NATIVE")] library $CACHE_FIRST_LIB_SHA256"
echo "device $(nvidia-smi --query-gpu=uuid,name,memory.used,memory.total --format=csv,noheader) visible=${CUDA_VISIBLE_DEVICES-unset}"
if [ -n "$(changed "$NATIVE")" ]; then
    echo "STOP: the native checkout has changes"; exit 3
fi
if [ -n "${EXPECT_NATIVE:-}" ] && [ -n "$(git -C "$NATIVE" diff --name-only "$EXPECT_NATIVE" HEAD | grep -v '^tests/')" ]; then
    echo "STOP: the native checkout's sources are not those of $EXPECT_NATIVE"; exit 3
fi
BASE=$(used)
if [ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader | wc -l)" != 1 ] && [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "STOP: more than one device and none chosen"; exit 3
fi
if [ "$(others)" != 0 ]; then
    echo "STOP: another process computes on the device"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; exit 3
fi

IFS=, read -r -a LIST <<< "$TRIALS"
for trial in "${LIST[@]}"; do
    for tree in "${TREES[@]}"; do
        name="${trial/ /-}-$(at "$tree" | cut -c1-8)"
        if [ $(( $(date +%s) - START + 65 )) -gt "$LIMIT" ]; then
            echo "STOP: no time left for $name"; exit 5
        fi
        CACHE_FIRST_TREE=$tree CACHE_FIRST_COMMIT=$(at "$tree") PYTHONPATH=$tree:$NATIVE \
            timeout 60 "$PY" -u "$HERE/load_cache_first_cuda.py" $trial 2>&1 | head -c 262144 > "$LOGS/$name.log"
        code=${PIPESTATUS[0]}
        grep -a '^CACHE_FIRST_TRIAL ' "$LOGS/$name.log" | cut -d' ' -f2- >> "$LOGS/trials.jsonl"
        echo "$name: exit $code, device has $(used) MiB in use ($BASE before), $(( $(date +%s) - START )) s"
        if [ "$code" != 0 ]; then
            echo "STOP: $name"; tr -cd '\11\12\15\40-\176' < "$LOGS/$name.log" | tail -15 | cut -c1-900; exit 4
        fi
        if [ "$(others)" != 0 ] || [ "$(used)" -gt $(( BASE + 64 )) ]; then
            echo "STOP: the device did not get its memory back after $name"; exit 4
        fi
    done
done
"$PY" "$HERE/load_cache_first_cuda.py" --table "$LOGS/trials.jsonl"
echo "CACHE-FIRST-DONE $(wc -l < "$LOGS/trials.jsonl") trials, $(du -sk "$LOGS" | cut -f1) KiB of logs, $(( $(date +%s) - START )) s"
