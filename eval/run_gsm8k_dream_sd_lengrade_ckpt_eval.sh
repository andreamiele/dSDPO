#!/bin/bash
# Dream-7B GSM8K self-distill checkpoints (L=256 train, length graded, target 160), full GSM8K (1319),
# fast_dllm threshold sweep at L=256. Same grid as run_gsm8k_dream_baseline_eval.sh.
# Skips thresholds that are already done, so an interrupted run can just be restarted.
#
# Usage:
#   ./run_gsm8k_dream_sd_lengrade_ckpt_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

MODEL=Dream-org/Dream-v0-Instruct-7B
RUNDIR=${RUNDIR:-/scicore/home/rothvo/xu0005/dSDPO/checkpoints/sd_gsm8k_fastdllm_dream_L256_lengrade_29591338}
RUN_NAME=$(basename "$RUNDIR")
DATASET=gsm8k
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=$(( 20000 + (${SLURM_JOB_ID:-$$} % 20000) ))

# Under SLURM, --gres already limits visible GPUs
if [ -n "$SLURM_JOB_ID" ]; then CVD_ASSIGN=(); else CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST"); fi

[ -d "$RUNDIR" ] || { echo "RUNDIR not found: $RUNDIR"; exit 1; }
CHECKPOINTS="500 1000 3736"  # peak train acc / dip / low-NFE end (wandb ttuihvcg)

CANVAS=256
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)
ROOT=eval_results_dream/${DATASET}/fastdllm

for STEP in $CHECKPOINTS; do
  CKPT="$RUNDIR/checkpoint-$STEP"
  [ -d "$CKPT" ] || { echo "---- $CKPT not found, skipping ----"; continue; }
  for THR in "${THRESHOLDS[@]}"; do
    OUT="$ROOT/${RUN_NAME}_ck${STEP}_L${CANVAS}/thr${THR}"
    mkdir -p "$OUT"
    if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
      echo "---- ck${STEP} thr=${THR} already done, skipping ----"; continue
    fi
    echo "================ ${DATASET} | ${RUN_NAME} ck${STEP} | thr=${THR} | L=${CANVAS} ================"
    env "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
      --dataset $DATASET --batch_size 8 --gen_length $CANVAS --block_length 32 \
      --remasking fast_dllm --threshold "$THR" \
      --model_path "$MODEL" --checkpoint_path "$CKPT" --output_dir "$OUT"
  done
done

echo "==== accuracy / NFE ===="
# Non-fatal (needs a cached tiktoken encoding offline); generations are already saved
python3 - <<PYEOF || echo "summary failed; rerun it locally after copying $ROOT/${RUN_NAME}_ck*"
import contextlib, glob, io, json, re
import numpy as np
from parse_and_get_acc import aggregate_results

for step in "$CHECKPOINTS".split():
    print(f"$DATASET | ${RUN_NAME} ck{step}")
    print(f"{'thr':>5} | {'acc%':>6} | {'NFE':>6} | n")
    for thr in "${THRESHOLDS[*]}".split():
        d = f"$ROOT/${RUN_NAME}_ck{step}_L$CANVAS/thr{thr}"
        gens = [g for fp in glob.glob(f"{d}/*_generations.json") for g in json.load(open(fp))["generations"]]
        if not gens:
            continue
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            aggregate_results(directory=d)
        acc = re.search(r"([0-9]+\.[0-9]+)%", buf.getvalue())
        print(f"{thr:>5} | {acc.group(1) if acc else '?':>6} | {np.mean([g['nfe'] for g in gens]):>6.1f} | {len(gens)}")
PYEOF
