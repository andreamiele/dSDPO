#!/bin/bash
# LLaDA GSM8K checkpoint eval (full 1319), fast_dllm threshold sweep at L=256; works for TSD and RFT runs.
# Restartable: thresholds that are already done are skipped.
#
# Usage:
#   RUNDIR=/path/to/run ./run_gsm8k_llada_ckpt_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

MODEL=GSAI-ML/LLaDA-8B-Instruct
: "${RUNDIR:?set RUNDIR}"
RUN_NAME=$(basename "$RUNDIR")
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=$(( 20000 + (${SLURM_JOB_ID:-$$} % 20000) ))

# Under SLURM, --gres already limits visible GPUs
if [ -n "$SLURM_JOB_ID" ]; then CVD_ASSIGN=(); else CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST"); fi

[ -d "$RUNDIR" ] || { echo "RUNDIR not found: $RUNDIR"; exit 1; }
CHECKPOINTS="2000 1000 3000 3736"  # common to TSD repro and RFT

CANVAS=256
THRESHOLDS=(0.99 0.9 0.95 0.8 0.7 0.6 0.5)  # paper-relevant thresholds first
ROOT=eval_results/fastdllm_gsm8k

for STEP in $CHECKPOINTS; do
  CKPT="$RUNDIR/checkpoint-$STEP"
  [ -d "$CKPT" ] || { echo "---- $CKPT not found, skipping ----"; continue; }
  for THR in "${THRESHOLDS[@]}"; do
    OUT="$ROOT/${RUN_NAME}_ck${STEP}_L${CANVAS}/thr${THR}"
    mkdir -p "$OUT"
    if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
      echo "---- ck${STEP} thr=${THR} already done, skipping ----"; continue
    fi
    echo "================ gsm8k | ${RUN_NAME} ck${STEP} | thr=${THR} | L=${CANVAS} ================"
    env "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
      --dataset gsm8k --batch_size 8 --gen_length $CANVAS --block_length 32 \
      --remasking fast_dllm --threshold "$THR" \
      --model_path "$MODEL" --checkpoint_path "$CKPT" --output_dir "$OUT"
  done
done

echo "==== accuracy / NFE ===="
python3 - <<PYEOF || echo "summary failed; rerun locally after copying $ROOT/${RUN_NAME}_ck*"
import contextlib, glob, io, json, re
import numpy as np
from parse_and_get_acc import aggregate_results

for step in "$CHECKPOINTS".split():
    print(f"gsm8k | ${RUN_NAME} ck{step}")
    print(f"{'thr':>5} | {'acc%':>6} | {'NFE':>6} | n")
    for thr in sorted("${THRESHOLDS[*]}".split(), key=float):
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
