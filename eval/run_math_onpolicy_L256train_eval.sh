#!/bin/bash
# Eval sweep for the MATH-500 L=256 ON-POLICY self-distill checkpoints (see
# diffu-grpo/slurm_scripts/self_distill_fastdllm_L256_math_onpolicy.yaml). Single-variable A/B
# against self_distill_fastdllm_L256_math.yaml (job 187566, naive/off-policy, same L=256
# canvas-matched raw-reward recipe): num_iterations=1 + sd_mc_samples=4 in place of 187566's
# num_iterations=4, num_train_epochs bumped so both land at the same total step budget. See the
# yaml for why beta=0.0 here (not 187566's 0.04) keeps that comparison clean.
#
# Cross-canvas: each checkpoint is evaluated separately at gen_length 128, 256, AND 512
# (block_length=32 throughout -- 4/8/16 blocks respectively). L=256 is native (matches the
# training canvas AND 187566's canvas -- the directly comparable "isolate on-policy vs
# off-policy only" eval); 128/512 test whether it generalizes to a shorter/longer canvas than it
# saw in training, same convention as the code on-policy evals (run_humaneval_sd_onpolicy_ckpt_L256train_local_eval.sh
# / run_mbpp_sd_onpolicy_ckpt_L256train_local_eval.sh). Output dirs are kept separate per canvas
# (..._ck<step>_L<canvas>/thr<thr>/) so none of the three collide.
# Checkpoints 500/1000/.../5000 (matches save_steps=500, save_total_limit=10 in the yaml -- edit
# CHECKPOINTS below if the run's actual save cadence differs). Local run (torchrun on
# N GPUs) -- for the scicore version, see ../slurm_scripts/eval_math_onpolicy_L256train_scicore.sbatch.
# Idempotent (skips a thr dir once it has exactly $NUM_GPUS *_generations.json files). Run this on
# whichever machine actually holds the checkpoints -- copy diffu-grpo/checkpoints/<run_name> over
# first if it's on a different server.
#
# Usage:
#   ./run_math_onpolicy_L256train_eval.sh [run_name] [gpu_id,gpu_id]
# Defaults to sd_math_fastdllm_L256_onpolicy_20276816 (the actual training job).
set -e
cd "$(dirname "$0")"

RUN_NAME=${1:-sd_math_fastdllm_L256_onpolicy_20276816}
GPU_LIST=${2:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29821

RUNDIR=../diffu-grpo/checkpoints/$RUN_NAME
LLADA=GSAI-ML/LLaDA-8B-Instruct
CHECKPOINTS=(500 1000 1500 2000)
CANVASES=(128 256 512)
THRESHOLDS=(0.6 0.7 0.8 0.9 0.95 0.99)

if [ ! -d "$RUNDIR" ]; then
  echo "RUNDIR not found: $RUNDIR"
  echo "(if the checkpoints live on a different machine, copy diffu-grpo/checkpoints/$RUN_NAME here first, or edit RUNDIR)"
  exit 1
fi

run_eval () {  # $1=ckpt_dir  $2=ckpt_step  $3=canvas  $4=thr
  local CKPT="$1" STEP="$2" CANVAS="$3" THR="$4"
  local OUT="eval_results/fastdllm_math/${RUN_NAME}_ck${STEP}_L${CANVAS}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- ck${STEP} L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  # Larger canvas -> larger per-sample activation footprint; match the batch_size=4-at-L512
  # precedent from run_humaneval_sd_lengrade_target160_ckpt_L256train_eval.sh to avoid OOM.
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ MATH-500 | ${RUN_NAME} ck${STEP} | thr=${THR} | L=${CANVAS} ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset math --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$LLADA" --checkpoint_path "$CKPT" --output_dir "$OUT"
}

for STEP in "${CHECKPOINTS[@]}"; do
  CKPT_DIR="$RUNDIR/checkpoint-$STEP"
  if [ ! -d "$CKPT_DIR" ]; then
    echo "---- checkpoint-$STEP not found under $RUNDIR, skipping ----"; continue
  fi
  for CANVAS in "${CANVASES[@]}"; do
    for THR in "${THRESHOLDS[@]}"; do
      run_eval "$CKPT_DIR" "$STEP" "$CANVAS" "$THR"
    done
  done
done

echo "==== accuracy / effective-tokens summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parse_and_get_acc import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_math/${RUN_NAME}_ck*_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "MATH-500 ${RUN_NAME} eval complete."
