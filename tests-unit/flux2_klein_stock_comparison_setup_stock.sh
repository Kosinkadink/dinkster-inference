#!/bin/bash
# Stock environment: the requirements of ComfyUI cf82f2ac in a fresh venv, with every package the
# candidate environment also has held to the candidate's version, except tokenizers and huggingface-hub, which the transformers
# package that only stock requires does not accept at the candidate's versions. Run once.
set -eu
K="$1"; export PIP_CACHE_DIR="$K/pipcache" PIP_DISABLE_PIP_VERSION_CHECK=1 TMPDIR="$K/tmp"
grep -v -i -E "^(dinkster|tokenizers|huggingface|hf-xet)" "$K/setup-candidate.freeze.txt" | grep "==" > "$K/setup-stock.constraints.txt"
python3.12 -m venv "$K/venv-stock"
. "$K/venv-stock/bin/activate"
python -m pip install -r "$K/stock/requirements.txt" -c "$K/setup-stock.constraints.txt"
python -m pip freeze > "$K/setup-stock.freeze.txt"
echo SETUP-STOCK-DONE
