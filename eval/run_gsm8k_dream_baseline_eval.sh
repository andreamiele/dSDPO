#!/bin/bash
# Dream-7B-Instruct base model, full GSM8K (1319), fast_dllm threshold sweep at L=256.
# All Dream results live under eval_results_dream/. Skips thresholds that are already done,
# so an interrupted run can just be restarted.
#
# Usage:
#   ./run_gsm8k_dream_baseline_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

MODEL=Dream-org/Dream-v0-Instruct-7B
DATASET=gsm8k
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=$(( 20000 + (${SLURM_JOB_ID:-$$} % 20000) ))

CANVAS=256
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)
ROOT=eval_results_dream/${DATASET}/fastdllm/baseline_L${CANVAS}

for THR in "${THRESHOLDS[@]}"; do
  OUT="$ROOT/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- thr=${THR} already done, skipping ----"; continue
  fi
  echo "================ ${DATASET} | Dream base | thr=${THR} | L=${CANVAS} ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset $DATASET --batch_size 8 --gen_length $CANVAS --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --suffix "dream_baseline_L${CANVAS}" --output_dir "$OUT"
done

echo "==== accuracy / NFE ===="
python3 - <<PYEOF
import contextlib, glob, io, json, re
import numpy as np
from parse_and_get_acc import aggregate_results

print("$DATASET")
print(f"{'thr':>5} | {'acc%':>6} | {'NFE':>6} | n")
for thr in "${THRESHOLDS[*]}".split():
    d = f"$ROOT/thr{thr}"
    gens = [g for fp in glob.glob(f"{d}/*_generations.json") for g in json.load(open(fp))["generations"]]
    if not gens:
        continue
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        aggregate_results(directory=d)
    acc = re.search(r"([0-9]+\.[0-9]+)%", buf.getvalue())
    print(f"{thr:>5} | {acc.group(1) if acc else '?':>6} | {np.mean([g['nfe'] for g in gens]):>6.1f} | {len(gens)}")
PYEOF
