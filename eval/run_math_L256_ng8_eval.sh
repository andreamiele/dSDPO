#!/bin/bash
# Eval sweep for the MATH-500 L=256 num_generations=8 ablation (roster #3/#4): does doubling
# group size from 4 to 8 fix the all-wrong-group / zero-advantage-signal problem on hard MATH
# problems? Two runs, same loop:
#   - advantage_ng8   (self_distill_fastdllm_L256_math_advantage_ng8.yaml)  -- advantage reward, ng=8
#   - rawreward_ng8   (self_distill_fastdllm_L256_math_rawreward_ng8.yaml)  -- raw reward, ng=8 (control)
# Comparing these two against each other (and against the ng=4 advantage run, #2) separates "was
# it just more samples" from "was it specifically advantage's negative-gradient mechanism".
#
# Evals checkpoints 500/1000 specifically (not auto-discovered), full 0.6-0.99 threshold grid,
# gen_length=256 (canvas-matched, same as #2/187566). Local run (torchrun on N GPUs). Idempotent
# (skips a thr dir that already has *_generations.json). Run this on whichever machine actually
# holds the checkpoints -- copy diffu-grpo/checkpoints/<run_name> over first if it's on a
# different server.
#
# Usage:
#   ./run_math_L256_ng8_eval.sh [gpu_id,gpu_id]
# Run names are fixed below (edit RUN_NAMES if yours have different SLURM job-id suffixes).
set -e
cd "$(dirname "$0")"

GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=30021

RUN_NAMES=(
  sd_math_fastdllm_L256_advantage_ng8_17567133
  sd_math_fastdllm_L256_rawreward_ng8_17596996
)
LLADA=GSAI-ML/LLaDA-8B-Instruct
CHECKPOINTS=(500 1000)
THRESHOLDS=(0.6 0.7 0.8 0.9 0.95 0.99)

run_eval () {  # $1=run_name  $2=ckpt_dir  $3=ckpt_step  $4=thr
  local RUN_NAME="$1" CKPT="$2" STEP="$3" THR="$4"
  local OUT="eval_results/fastdllm_math/${RUN_NAME}_ck${STEP}/thr${THR}"
  mkdir -p "$OUT"
  if ls "$OUT"/*_generations.json >/dev/null 2>&1; then
    echo "---- ${RUN_NAME} ck${STEP} thr=${THR} already done, skipping ----"; return 0
  fi
  echo "================ MATH-500 | ${RUN_NAME} ck${STEP} | thr=${THR} | L=256 ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset math --batch_size 8 --gen_length 256 --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$LLADA" --checkpoint_path "$CKPT" --output_dir "$OUT"
}

for RUN_NAME in "${RUN_NAMES[@]}"; do
  RUNDIR="../diffu-grpo/checkpoints/$RUN_NAME"
  if [ ! -d "$RUNDIR" ]; then
    echo "RUNDIR not found: $RUNDIR -- skipping"
    echo "(if the checkpoints live on a different machine, copy diffu-grpo/checkpoints/$RUN_NAME here first)"
    continue
  fi
  for STEP in "${CHECKPOINTS[@]}"; do
    CKPT_DIR="$RUNDIR/checkpoint-$STEP"
    if [ ! -d "$CKPT_DIR" ]; then
      echo "---- checkpoint-$STEP not found under $RUNDIR, skipping ----"; continue
    fi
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

run_names = [$(printf '"%s", ' "${RUN_NAMES[@]}")]
for run_name in run_names:
    print(f"\n#### {run_name} ####")
    for d in sorted(glob.glob(f"eval_results/fastdllm_math/{run_name}_ck*/thr*")):
        files = glob.glob(f"{d}/*_generations.json")
        if not files:
            continue
        nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
        nfe = float(np.mean(nfes)) if nfes else None
        print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
        aggregate_results(directory=d)
PYEOF
echo "MATH-500 L=256 ng8 ablation eval complete."
