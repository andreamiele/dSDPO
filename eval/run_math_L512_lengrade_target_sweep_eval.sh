#!/bin/bash
# Eval sweep for the MATH-500 L=512 length-graded sd_length_target bracket sweep (300 and 450,
# bracketing the target=400 run already evaluated separately). See
# diffu-grpo/slurm_scripts/self_distill_fastdllm_L512_math_lengrade_target{300,450}.yaml for the
# training configs -- 300 is the aggressive arm (expected to over-sharpen faster), 450 is the
# loose arm (expected to have a wider usable checkpoint window).
#
# Evals BOTH runs in one go (auto-discovers every checkpoint-<step> under each run dir), full
# 0.6-0.99 threshold grid. Local run (torchrun on N GPUs). Idempotent. Run this on whichever
# machine actually holds the checkpoints -- copy diffu-grpo/checkpoints/<run_name> over first if
# it's on a different server.
#
# Usage:
#   ./run_math_L512_lengrade_target_sweep_eval.sh [gpu_id,gpu_id]
# Run names are fixed below (edit RUN_NAMES if yours have different SLURM job-id suffixes).
set -e
cd "$(dirname "$0")"

GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=30011

declare -A RUN_NAMES=(
  [300]="sd_math_fastdllm_L512_lengrade_target300_17456272"
  [450]="sd_math_fastdllm_L512_lengrade_target450_17456273"
)
LLADA=GSAI-ML/LLaDA-8B-Instruct
THRESHOLDS=(0.6 0.7 0.8 0.9 0.95 0.99)

run_eval () {  # $1=run_name  $2=ckpt_dir  $3=ckpt_step  $4=thr
  local RUN_NAME="$1" CKPT="$2" STEP="$3" THR="$4"
  local OUT="eval_results/fastdllm_math/${RUN_NAME}_ck${STEP}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- ${RUN_NAME} ck${STEP} thr=${THR} already done, skipping ----"; return 0
  fi
  echo "================ MATH-500 | ${RUN_NAME} ck${STEP} | thr=${THR} | L=512 ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset math --batch_size 4 --gen_length 512 --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$LLADA" --checkpoint_path "$CKPT" --output_dir "$OUT"
}

for TARGET in 300 450; do
  RUN_NAME="${RUN_NAMES[$TARGET]}"
  RUNDIR="../diffu-grpo/checkpoints/$RUN_NAME"
  if [ ! -d "$RUNDIR" ]; then
    echo "RUNDIR not found: $RUNDIR (target=$TARGET) -- skipping"
    echo "(if the checkpoints live on a different machine, copy diffu-grpo/checkpoints/$RUN_NAME here first)"
    continue
  fi
  for CKPT_DIR in "$RUNDIR"/checkpoint-*; do
    [ -d "$CKPT_DIR" ] || continue
    STEP=$(basename "$CKPT_DIR" | sed 's/checkpoint-//')
    for THR in "${THRESHOLDS[@]}"; do
      run_eval "$RUN_NAME" "$CKPT_DIR" "$STEP" "$THR"
    done
  done
done

echo "==== accuracy / effective-tokens summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parse_and_get_acc import aggregate_results

for target, run_name in [(300, "${RUN_NAMES[300]}"), (450, "${RUN_NAMES[450]}")]:
    print(f"\n#### target={target} ({run_name}) ####")
    for d in sorted(glob.glob(f"eval_results/fastdllm_math/{run_name}_ck*/thr*")):
        files = glob.glob(f"{d}/*_generations.json")
        if not files:
            continue
        nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
        nfe = float(np.mean(nfes)) if nfes else None
        print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
        aggregate_results(directory=d)
PYEOF
echo "MATH-500 target=300/450 sweep eval complete."
