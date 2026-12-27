#!/bin/bash
# Runs h3_probe.py once for each line of the file named by the first argument; a line is
# "<label> [NAME=value ...] <probe arguments>". Reports go to $PROBE_OUT/h3py-<label>.json.
# PROBE_PYTHON is the Python to use (default python); dinkster_inference comes from PYTHONPATH.
# HOLD=<GiB> starts a second process holding that much of the card before the probe;
# HOLD_AFTER=<seconds>:<GiB> starts it beside the probe, taking the memory after the delay
# (HOLD_TRIES attempts, default 1). MEMMAX=<size> runs the probe in a systemd user scope
# limited to that much host memory with no swap. Other NAME=value pairs are set in the
# probe's environment.
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PROBE_PYTHON:-python}
OUT=${PROBE_OUT:-.}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
while read -r label rest; do
  [ -z "$label" ] && continue
  case "$label" in \#*) continue ;; esac
  envs=(); hold=""; hold_after=""; memmax=""; tries=1
  set -- $rest
  while [ $# -gt 0 ]; do
    case "$1" in
      HOLD=*) hold=${1#HOLD=} ;;
      HOLD_AFTER=*) hold_after=${1#HOLD_AFTER=} ;;
      HOLD_TRIES=*) tries=${1#HOLD_TRIES=} ;;
      MEMMAX=*) memmax=${1#MEMMAX=} ;;
      --*) break ;;
      *=*) envs+=("$1") ;;
      *) break ;;
    esac
    shift
  done
  echo "=== $label: $rest"
  holder=""
  if [ -n "$hold" ]; then
    "$PY" -u "$HERE/hold_vram.py" --gib "$hold" > "$OUT/h3py-$label.holder" 2>&1 &
    holder=$!
    for _ in $(seq 60); do grep -q HOLDER "$OUT/h3py-$label.holder" && break; sleep 0.5; done
    cat "$OUT/h3py-$label.holder"
  elif [ -n "$hold_after" ]; then
    "$PY" -u "$HERE/hold_vram.py" --delay "${hold_after%%:*}" --gib "${hold_after##*:}" --tries "$tries" > "$OUT/h3py-$label.holder" 2>&1 &
    holder=$!
  fi
  wrap=()
  [ -n "$memmax" ] && wrap=(systemd-run --user --scope --quiet -p MemoryMax="$memmax" -p MemorySwapMax=0)
  (cd "$HERE" && env "${envs[@]}" "${wrap[@]}" "$PY" -u h3_probe.py "$@" --json "$OUT/h3py-$label.json" 2>&1) | grep -v "^REPORT" | cut -c1-1200
  echo "probe exit ${PIPESTATUS[0]}"
  if [ -n "$holder" ]; then
    [ -n "$hold_after" ] && cat "$OUT/h3py-$label.holder"
    kill "$holder" 2>/dev/null; wait "$holder" 2>/dev/null
  fi
  sleep 2
done < "$1"
echo SET-DONE
