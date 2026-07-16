#!/bin/bash
# Cross-canvas eval: the L=256 advantage-weighted checkpoints (trained with
# max_completion_length=256, see self_distill_fastdllm_L256_math_advantage.yaml), evaluated with
# gen_length=512 instead -- same idea as the base@L256-vs-base@L512 comparison, now for the
# trained checkpoints. Does giving the model more room at inference time change anything, or is
# the accuracy-ceiling regression (ck500 tops out at 35.0%, still below base@L256's 37.4% -- see
# math500_L256_advantage_acc_vs_nfe.png) a property of the model itself, not the eval canvas?
#
# Output goes to a distinctly-named dir (suffix _L512eval) so it doesn't collide with the
# existing L=256 eval results for the same run. Evals checkpoints 500/1000/1500 specifically (not
# auto-discovered). Local run (torchrun on N GPUs). Idempotent. Run this on whichever machine
# actually holds the checkpoints -- copy diffu-grpo/checkpoints/<run_name> over first if it's on
# a different server.
#
# Usage:
#   ./run_math_L256_advantage_evalL512.sh [run_name] [gpu_id,gpu_id]
# Defaults to dsdpo_fast_sd_math_L256_advantage_17317502 (trained on dmi-talos) and GPUs 4,5.
set -e
cd "$(dirname "$0")"

RUN_NAME=${1:-dsdpo_fast_sd_math_L256_advantage_17317502}
GPU_LIST=${2:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29911

RUNDIR=../diffu-grpo/checkpoints/$RUN_NAME
LLADA=GSAI-ML/LLaDA-8B-Instruct
CHECKPOINTS=(500 1000 1500)
THRESHOLDS=(0.6 0.7 0.8 0.9 0.95 0.99)

if [ ! -d "$RUNDIR" ]; then
  echo "RUNDIR not found: $RUNDIR"
  echo "(if the checkpoints live on a different machine, copy diffu-grpo/checkpoints/$RUN_NAME here first, or edit RUNDIR)"
  exit 1
fi

run_eval () {  # $1=ckpt_dir  $2=ckpt_step  $3=thr
  local CKPT="$1" STEP="$2" THR="$3"
  local OUT="eval_results/fastdllm_math/${RUN_NAME}_L512eval_ck${STEP}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- ck${STEP} thr=${THR} already done, skipping ----"; return 0
  fi
  echo "================ MATH-500 | ${RUN_NAME} ck${STEP} | thr=${THR} | trained L=256, eval L=512 ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset math --batch_size 4 --gen_length 512 --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$LLADA" --checkpoint_path "$CKPT" --output_dir "$OUT"
}

for STEP in "${CHECKPOINTS[@]}"; do
  CKPT_DIR="$RUNDIR/checkpoint-$STEP"
  if [ ! -d "$CKPT_DIR" ]; then
    echo "---- checkpoint-$STEP not found under $RUNDIR, skipping ----"; continue
  fi
  for THR in "${THRESHOLDS[@]}"; do
    run_eval "$CKPT_DIR" "$STEP" "$THR"
  done
done

echo "==== accuracy / effective-tokens summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parse_and_get_acc import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_math/${RUN_NAME}_L512eval_ck*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "MATH-500 ${RUN_NAME} (eval@L512) complete."
