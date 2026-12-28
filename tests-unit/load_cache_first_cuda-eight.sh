#!/bin/bash
# Run only inside an approved exclusive claim on the single-card Plus2 host.
set -euo pipefail
if [ "$#" != 6 ]; then
    echo "usage: run_eight.sh PYTHON NATIVE LOGS BASE57 BASE806 COMBINED" >&2
    exit 3
fi
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$1 NATIVE=$2 LOGS=$3 BASE=$4 HEAD=$5 COMBINED=$6
test ! -e "$LOGS"
test "$(git -C "$COMBINED" rev-parse HEAD)" = db1926b980089b1f02ee244b2ddd8dd596592969
test "$(git -C "$NATIVE" rev-parse HEAD)" = 2d6e23a1063734efdd1635963c9a29cffad724fd
test -n "${CUDA_VISIBLE_DEVICES:-}"
test "${DINKSTER_ACCELERATOR:-}" != cpu
DEVICE=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader)
test "$(printf '%s\n' "$DEVICE" | wc -l)" = 1
test "${DEVICE%%,*}" = "$CUDA_VISIBLE_DEVICES"
[[ "$DEVICE" == *"NVIDIA GeForce RTX 5070 Ti"* ]]
mkdir "$LOGS"
"$PY" -c 'import importlib.metadata as m, json, platform; print(json.dumps({"python": platform.python_version(), "packages": sorted((d.metadata["Name"], d.version) for d in m.distributions())}, sort_keys=True))' > "$LOGS/dependencies.json"
export EXPECT_NATIVE=2d6e23a1063734efdd1635963c9a29cffad724fd
TRIALS='pooldyn partial' LIMIT=240 \
    EXPECT_TREES='57e800a6a948e8a56f5e85d143a4f3d0dd70209b 806b344a17512262cb799a77851ad07517838aff' \
    bash "$HERE/load_cache_first_cuda.sh" "$PY" "$NATIVE" "$LOGS/controls" "$BASE" "$HEAD"
TRIALS='pool fit,pool partial,pooldyn partial,vbar fit,vbar partial,ondemand fit' \
    LIMIT=480 EXPECT_TREES=db1926b980089b1f02ee244b2ddd8dd596592969 \
    bash "$HERE/load_cache_first_cuda.sh" "$PY" "$NATIVE" "$LOGS/combined" "$COMBINED"
cat "$LOGS/controls/trials.jsonl" "$LOGS/combined/trials.jsonl" > "$LOGS/eight.jsonl"
"$PY" "$HERE/load_cache_first_cuda.py" --table "$LOGS/eight.jsonl"
