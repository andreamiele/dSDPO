#!/bin/bash
# Eval sweep for the MATH-500 L=256 advantage-weighted self-distill checkpoints (see
# diffu-grpo/slurm_scripts/self_distill_fastdllm_L256_math_advantage.yaml -- same canvas-matched
# L=256 canvas as 187566, but sd_raw_rewards=false). Experiment #1 of the MATH-500 plan, the
# top-priority diagnostic: does advantage-weighting recover 187566's accuracy ceiling (32.4% <
# base's 37.4%)?
#
# Evals checkpoints 500/1000/1500 specifically (not auto-discovered -- deliberately not sweeping
# every later checkpoint, since the L=512 runs showed accuracy degrading past the early
# checkpoints from over-sharpening). Local run (torchrun on N GPUs). Idempotent (skips a thr dir
# that already has *_generations.json). Run this on whichever machine actually holds the
# checkpoints -- copy diffu-grpo/checkpoints/<run_name> over first if it's on a different server.
#
# Usage:
#   ./run_math_L256_advantage_eval.sh [run_name] [gpu_id,gpu_id]
# Defaults to dsdpo_fast_sd_math_L256_advantage_17317502 (trained on dmi-talos) and GPUs 4,5.
set -e
cd "$(dirname "$0")"

RUN_NAME=${1:-dsdpo_fast_sd_math_L256_advantage_17317502}
GPU_LIST=${2:-4,5}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29811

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
  local OUT="eval_results/fastdllm_math/${RUN_NAME}_ck${STEP}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- ck${STEP} thr=${THR} already done, skipping ----"; return 0
  fi
  echo "================ MATH-500 | ${RUN_NAME} ck${STEP} | thr=${THR} | L=256 advantage ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset math --batch_size 8 --gen_length 256 --block_length 32 \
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

for d in sorted(glob.glob("eval_results/fastdllm_math/${RUN_NAME}_ck*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "MATH-500 ${RUN_NAME} eval complete."
