#!/bin/bash
# Eval sweep for a MATH-500 L=512 length-graded self-distill checkpoint (see
# diffu-grpo/slurm_scripts/self_distill_fastdllm_L512_math_lengrade.yaml). Auto-discovers every
# checkpoint-<step> under the run dir and sweeps the standard threshold grid for each, local run
# (2 GPUs), matching the eval_math_sd187566.sbatch pattern but driven from a shell script instead
# of sbatch. Idempotent (skips a thr dir that already has *_generations.json).
#
# Usage:
#   ./run_math_L512_lengrade_eval.sh [run_name] [gpu_id,gpu_id]
# Defaults to the run named on the command line when this was written; override for later runs
# (e.g. the queued sd_length_target=450 run).
set -e
cd "$(dirname "$0")"

RUN_NAME=${1:-sd_math_fastdllm_L512_lengrade_20260713_090723}
GPU_LIST=${2:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29611

RUNDIR=../diffu-grpo/checkpoints/$RUN_NAME
LLADA=GSAI-ML/LLaDA-8B-Instruct

# Per-checkpoint threshold grids (checkpoint-500 already has full coverage below 0.95, so only
# top up the high end; checkpoint-1000 gets the full sweep).
declare -A THRESHOLDS_BY_STEP=(
  [500]="0.95 0.99"
  [1000]="0.6 0.7 0.8 0.9 0.95 0.99"
)

if [ ! -d "$RUNDIR" ]; then
  echo "RUNDIR not found: $RUNDIR"; exit 1
fi

run_eval () {  # $1=ckpt_dir  $2=ckpt_step  $3=thr
  local CKPT="$1" STEP="$2" THR="$3"
  local OUT="eval_results/fastdllm_math/${RUN_NAME}_ck${STEP}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- ck${STEP} thr=${THR} already done, skipping ----"; return 0
  fi
  echo "================ MATH-500 | ${RUN_NAME} ck${STEP} | thr=${THR} | L=512 ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset math --batch_size 4 --gen_length 512 --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$LLADA" --checkpoint_path "$CKPT" --output_dir "$OUT"
}

for CKPT_DIR in "$RUNDIR"/checkpoint-*; do
  [ -d "$CKPT_DIR" ] || continue
  STEP=$(basename "$CKPT_DIR" | sed 's/checkpoint-//')
  THRESHOLDS="${THRESHOLDS_BY_STEP[$STEP]:-}"
  if [ -z "$THRESHOLDS" ]; then
    echo "---- ck${STEP}: no threshold grid configured, skipping ----"; continue
  fi
  for THR in $THRESHOLDS; do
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
