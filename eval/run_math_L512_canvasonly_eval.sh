#!/bin/bash
# Eval sweep for the MATH-500 L=512 canvas-only control checkpoint (see
# diffu-grpo/slurm_scripts/self_distill_fastdllm_L512_math_canvasonly.yaml -- same L=512 canvas
# and sd_raw_rewards=true as the length-graded run, but sd_length_penalty=0/no-op). Experiment #2
# of the MATH-500 plan: isolates whether the length-graded run's NFE-compression-without-
# accuracy-loss comes from the length grading itself or just from training at a bigger canvas.
#
# Auto-discovers every checkpoint-<step> under the run dir and sweeps the full threshold grid for
# each (local run, torchrun on N GPUs). Idempotent (skips a thr dir that already has
# *_generations.json). Run this on whichever machine actually holds the checkpoints -- if the run
# lives on a different server than this checkout, either copy diffu-grpo/checkpoints/<run_name>
# over first, or point RUNDIR below at wherever it actually is.
#
# Usage:
#   ./run_math_L512_canvasonly_eval.sh [run_name] [gpu_id,gpu_id]
# Defaults to sd_math_fastdllm_L512_canvasonly_20260713_223317 (trained on dmi-talos,
# ~/dSDPO/diffu-grpo/checkpoints/ there) -- copy/sync that run dir into
# diffu-grpo/checkpoints/ on whichever machine actually runs this eval, or override with a
# different run_name for later runs.
set -e
cd "$(dirname "$0")"

RUN_NAME=${1:-sd_math_fastdllm_L512_canvasonly_20260713_223317}
GPU_LIST=${2:-4,5}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29711

RUNDIR=../diffu-grpo/checkpoints/$RUN_NAME
LLADA=GSAI-ML/LLaDA-8B-Instruct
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
  echo "================ MATH-500 | ${RUN_NAME} ck${STEP} | thr=${THR} | L=512 canvas-only ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset math --batch_size 4 --gen_length 512 --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$LLADA" --checkpoint_path "$CKPT" --output_dir "$OUT"
}

for CKPT_DIR in "$RUNDIR"/checkpoint-*; do
  [ -d "$CKPT_DIR" ] || continue
  STEP=$(basename "$CKPT_DIR" | sed 's/checkpoint-//')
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
