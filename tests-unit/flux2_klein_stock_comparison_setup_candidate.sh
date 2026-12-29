#!/bin/bash
# Candidate environment: the wheel built from dinkster-inference 9ea9792d, installed in a fresh
# venv with every requirement from the index. Run once; nothing is checked again at run time.
set -eu
K="$1"; export PIP_CACHE_DIR="$K/pipcache" PIP_DISABLE_PIP_VERSION_CHECK=1 TMPDIR="$K/tmp"
mkdir -p "$K/tmp" "$K/build-src" "$K/dist"
git -C "$K/candidate-src" archive 9ea9792d4d2b52dc4b69874f0fec69de46330887 | tar -x -C "$K/build-src"
python3.12 -m venv "$K/venv-candidate"
. "$K/venv-candidate/bin/activate"
python -m pip install -q build
python -m build --wheel --outdir "$K/dist" "$K/build-src"
python -m pip install "$K"/dist/*.whl
python -m pip freeze > "$K/setup-candidate.freeze.txt"
echo SETUP-CANDIDATE-DONE
