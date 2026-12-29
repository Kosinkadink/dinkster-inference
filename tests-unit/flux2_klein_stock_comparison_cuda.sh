#!/bin/bash
# Three alternating pairs of flux2_klein_stock_comparison_cuda.py, stock then candidate, each a
# fresh process alone on the one claimed device, after a short pair that only shows both start.
# Usage: flux2_klein_stock_comparison_cuda.sh <prepared directory> <output directory>
# The prepared directory holds venv-stock, venv-candidate and the stock checkout; it is prepared
# once before this runs and is not examined here.
K="$1"; OUT="$2"; BUDGET_GIB=${BUDGET_GIB:-6}
H=$(dirname "$(readlink -f "$0")")/flux2_klein_stock_comparison_cuda.py
M=${MODELS:-/home/jed/models/flux2-klein-4b}
export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync TMPDIR="$K/tmp" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT" "$TMPDIR"; cd "$OUT" || exit 2
date -u +"began %FT%TZ"
nvidia-smi --query-gpu=name,uuid,memory.used,memory.total --format=csv,noheader
# The reserve that leaves the budget, of the memory PyTorch reports for the device; worked out once.
RESERVE=$("$K/venv-candidate/bin/python" -c "import torch; print(repr((torch.cuda.mem_get_info()[1] - $BUDGET_GIB * 1024 ** 3) / 1024 ** 3))") || exit 2
echo "budget $BUDGET_GIB GiB, --reserve-vram $RESERVE for both arms"
cat "$M"/text_encoders/qwen_3_4b.safetensors "$M"/diffusion_models/flux-2-klein-base-4b.safetensors "$M"/vae/flux2-vae.safetensors > /dev/null
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 100 > "$OUT/device.csv" &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
run() {
  name=$1; arm=$2; shift 2; s=$(date +%s)
  timeout 1200 "$K/venv-$arm/bin/python" -u "$H" --arm "$arm" --stock "$K/stock" --models "$M" --out "$OUT" --name "$name" --reserve-vram "$RESERVE" "$@" > "$OUT/$name.log" 2>&1
  code=$?
  echo "=== $name: exit $code after $(( $(date +%s) - s )) s, $(grep -a -c '^JOB ' "$OUT/$name.log") jobs"
  return $code
}
run start-stock stock --size 512 --steps 2 && run start-candidate candidate --size 512 --steps 2 || { echo "STOP: a side did not start"; exit 3; }
for pair in 1 2 3; do
  for arm in stock candidate; do
    run "pair$pair-$arm" "$arm" || { echo "STOP: pair$pair-$arm"; exit 4; }
  done
done
date -u +"ended %FT%TZ"
echo PAIRS-DONE
