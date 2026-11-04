#!/bin/bash
# dParallel-Dream (Zigeng/dParallel_Dream_7B_Instruct), full GSM8K (1319), L=128/256/512.
# Two sweeps, same grids as the LLaDA dParallel runs:
#   fast_dllm         confidence threshold (same decoder as our base/SD curves)
#   fast_dllm_entropy entropy threshold in nats (dParallel's native decoder)
# Skips thresholds that are already done, so an interrupted run can just be restarted.
#
# Usage:
#   ./run_gsm8k_dream_dparallel_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

MODEL=Zigeng/dParallel_Dream_7B_Instruct
DATASET=gsm8k
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=$(( 20000 + (${SLURM_JOB_ID:-$$} % 20000) ))

CANVASES=(256 128 512)  # 256 first: it pairs with the Dream base / SD runs
CONF_THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)
ENT_THRESHOLDS=(0.3 0.5 0.7 1.0)
ROOT=eval_results_dream/${DATASET}/fastdllm

run_eval () {  # $1=remasking  $2=run tag  $3=canvas  $4=threshold
  local REMASK="$1" TAG="$2" CANVAS="$3" THR="$4"
  local OUT="$ROOT/$TAG/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- $TAG thr=${THR} already done, skipping ----"; return 0
  fi
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ ${DATASET} | dParallel-Dream | ${REMASK} thr=${THR} | L=${CANVAS} ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset $DATASET --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
    --remasking "$REMASK" --threshold "$THR" \
    --model_path "$MODEL" --suffix "dream_${TAG}" --output_dir "$OUT"
}

for CANVAS in "${CANVASES[@]}"; do
  for THR in "${CONF_THRESHOLDS[@]}"; do run_eval fast_dllm "dparallel_L${CANVAS}" "$CANVAS" "$THR"; done
  for THR in "${ENT_THRESHOLDS[@]}"; do run_eval fast_dllm_entropy "dparallel_entropy_L${CANVAS}" "$CANVAS" "$THR"; done
done

echo "==== accuracy / NFE ===="
python3 - <<PYEOF
import contextlib, glob, io, json, re
import numpy as np
from parse_and_get_acc import aggregate_results

runs = [(f"{name}_L{c}", thrs) for c in "${CANVASES[*]}".split()
        for name, thrs in [("dparallel", "${CONF_THRESHOLDS[*]}"), ("dparallel_entropy", "${ENT_THRESHOLDS[*]}")]]
for tag, thrs in runs:
    print(f"$DATASET | {tag}")
    print(f"{'thr':>5} | {'acc%':>6} | {'NFE':>6} | n")
    for thr in thrs.split():
        d = f"$ROOT/{tag}/thr{thr}"
        gens = [g for fp in glob.glob(f"{d}/*_generations.json") for g in json.load(open(fp))["generations"]]
        if not gens:
            continue
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            aggregate_results(directory=d)
        acc = re.search(r"([0-9]+\.[0-9]+)%", buf.getvalue())
        print(f"{thr:>5} | {acc.group(1) if acc else '?':>6} | {np.mean([g['nfe'] for g in gens]):>6.1f} | {len(gens)}")
PYEOF
