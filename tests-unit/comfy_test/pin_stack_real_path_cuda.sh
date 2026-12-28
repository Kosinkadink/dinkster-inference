#!/bin/bash
# Runs the cases of pin_stack_real_path_cuda.py once, each in its own process, on the device a
# claim was taken for, and stops at the first that is not a pass.
#
#   pin_stack_real_path_cuda.sh PYTHON LOG_DIRECTORY
#
# PYTHON is the interpreter of an environment with the pinned dinkster-aimdo. The tree this
# file is in must be clean. A case passes when its process exits 0 with a receipt, no thread
# raised, the stack race was not seen, and no weight has a dirty pin whose bytes differ from
# the bytes written to it. Nothing is retried. At most 570 s of cases and 4 MiB of logs.
set -u
PY=$1
LOGS=$2
BASE=e192893d3e9934b1d94d0baa86342ed63e237a0e
T=tests-unit/comfy_test/pin_stack_real_path_cuda.py
CASES="protected-write protected-read shared-write shared-read"
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1
unset PYTHONPATH
cd "$(dirname "$0")/../.." || exit 1
began=$(date +%s)

echo "source $(git rev-parse HEAD) changed=[$(git status --short | tr '\n' ' ')]"
echo "differs from $BASE in [$(git diff --name-only $BASE HEAD | tr '\n' ' ')] library tree $(git rev-parse HEAD:dinkster_inference) base $(git rev-parse $BASE:dinkster_inference)"
echo "harness $(sha256sum $T | cut -d' ' -f1) launcher $(sha256sum "$0" | cut -d' ' -f1)"
"$PY" -c "
import hashlib, pathlib, importlib.metadata as m, dinkster_aimdo.control as c
print('ENV', {n: m.version(n) for n in ('dinkster-aimdo', 'torch')}, 'lib', hashlib.sha256((pathlib.Path(c.__file__).parent / 'aimdo.so').read_bytes()).hexdigest())"
echo "before $(nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader | tr '\n' ';')"
if [ -n "$(git status --short)" ]; then
    echo "PIN_STACK_REAL_PATH_STOPPED the tree is not clean"
    exit 1
fi

stopped=
for case in $CASES; do
    left=$((570 - ($(date +%s) - began)))
    if [ $left -lt 30 ]; then
        stopped="out of time before $case"
        break
    fi
    log=$LOGS/pin-real-path.$case.log
    timeout -k 5 $((left < 120 ? left : 120)) "$PY" -u $T $case 2>&1 | head -c 1048576 > "$log"
    code=${PIPESTATUS[0]}
    verdict=$("$PY" - "$case" "$log" "$code" <<'EOF'
import json
import sys

case, path, code = sys.argv[1:]
stages = {}
for line in open(path, errors="replace"):
    parts = line.rstrip("\n").split(" ", 3)
    if len(parts) == 4 and parts[:2] == ["PIN_STACK_REAL_PATH", case] and parts[3].startswith("{"):
        try:
            stages[parts[2]] = json.loads(parts[3])
        except ValueError:
            pass
reasons = []
if code != "0":
    reasons.append("did not return" if code == "124" else f"exit {code}")
setup = stages.get("setup", {}).get("setup")
if setup is None:
    reasons.append("no setup facts")
else:
    for name in ("target", "below"):
        facts = setup[name]
        if facts["has_pin"] and facts["dirty"] and facts["pin_equal"] is False:
            reasons.append(f"the dirty pin of the weight {name} differs from the bytes written to it")
last = stages.get("receipt")
if last is None:
    reasons.append("no receipt")
else:
    raised = last.get("errors", []) + last.get("retry", {}).get("errors", []) + last.get("shared", {}).get("errors", [])
    if raised:
        reasons.append(f"a thread raised: {raised}")
    if last.get("stack_race_seen"):
        reasons.append("the stack race was seen")
    if "error" in last.get("cleanup", {}):
        reasons.append("cleanup failed")
print("; ".join(reasons) if reasons else "pass")
EOF
)
    echo "PIN_STACK_REAL_PATH $case exit $code, $(stat -c %s "$log") bytes, $(($(date +%s) - began)) s in all: $verdict"
    if [ "$verdict" != pass ]; then
        stopped="$case: $verdict"
        break
    fi
done

echo "after $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ';') processes [$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';')]"
if [ -n "$stopped" ]; then
    echo "PIN_STACK_REAL_PATH_STOPPED $stopped"
    exit 1
fi
echo PIN_STACK_REAL_PATH_DONE
