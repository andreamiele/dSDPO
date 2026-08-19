#!/bin/bash
# Cross-canvas fast_dllm threshold sweep for checkpoint-2000 of the L=256 code
# self-distillation run (sd_code_fastdllm_L256_naive_19409652, KodCode-trained, pure naive SD),
# evaluated on the held-out LiveCodeBench subset. gen_length 128/256/512 (block_length=32
# throughout): L=256 matches the training canvas; 128/512 test whether the NFE-compression
# result generalizes to a shorter/longer canvas than the model was trained at. Companion sweep
# to run_livecodebench_baseline_eval.sh, which now covers the same three canvases for the raw
# base model.
#
# Reads from checkpoints_keep/ (protected snapshot, immune to the training run's
# save_total_limit rotation -- see run_livecodebench_sd_ckpt_L256train_eval.sh's header for the
# race-condition history that made that snapshot necessary).
#
# L=256 already has full 7-threshold data from the earlier single-canvas sweep -- the
# idempotent skip below reuses it, so this only adds 128 and 512.
#
# Usage:
#   ./run_livecodebench_sd_ck2000_crosscanvas_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

RUNDIR=/scicore/home/boguno0000/miele0000/dSDPO_artifacts/checkpoints_keep/sd_code_fastdllm_L256_naive_19409652
RUN_NAME=$(basename "$RUNDIR")
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))  # per-job unique, not fixed -- avoids EADDRINUSE when jobs co-locate on one node

if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

MODEL=GSAI-ML/LLaDA-8B-Instruct
STEP=2000
CANVASES=(128 256 512)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

CKPT_DIR="$RUNDIR/checkpoint-$STEP"
if [ ! -d "$CKPT_DIR" ]; then
  echo "checkpoint-$STEP not found under $RUNDIR"
  exit 1
fi

run_eval () {  # $1=canvas  $2=thr
  local CANVAS="$1" THR="$2"
  local OUT="eval_results/fastdllm_code/${RUN_NAME}_ck${STEP}_L${CANVAS}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ LiveCodeBench | ${RUN_NAME} ck${STEP} | thr=${THR} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset livecodebench --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --checkpoint_path "$CKPT_DIR" --output_dir "$OUT"
}

for CANVAS in "${CANVASES[@]}"; do
  for THR in "${THRESHOLDS[@]}"; do
    run_eval "$CANVAS" "$THR"
  done
done

echo "==== pass@1 / NFE summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parser_json import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_code/${RUN_NAME}_ck${STEP}_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "LiveCodeBench ck2000 cross-canvas sweep complete."
