#!/bin/bash
# Eval sweep for the MATH-500 L=512 advantage-weighted checkpoint (roster #9, see
# diffu-grpo/slurm_scripts/self_distill_fastdllm_L512_math_advantage.yaml). Native L=512
# train+eval, advantage reward (sd_raw_rewards=false), NO length penalty (sd_length_penalty stays
# at its 0.0 default -- deliberately isolating advantage+canvas before compounding with length
# grading, see the yaml's own comment block).
#
# Motivation: cross-canvas eval of the L=256-trained advantage checkpoint (#11/#12) jumped from
# "below base@L256 everywhere" to "tracking/beating base@L512" just by evaluating at gen_length=512
# -- despite never training at L=512. This run tests whether training advantage NATIVELY at L=512
# (not just eval-stretching an L=256 checkpoint) matches or beats it, and whether it can match
# length-graded (target=400, #5) without the length-penalty machinery.
#
# Auto-discovers every checkpoint-<step> under the run dir and sweeps the full threshold grid for
# each. Meant to run on dmi-talos, where the checkpoint lives -- NOT this machine. Local run
# (torchrun on N GPUs). Idempotent (skips a thr dir once it has exactly $NUM_GPUS
# *_generations.json files -- a crashed/partial job gets correctly retried, not silently skipped).
#
# Usage:
#   ./run_math_L512_advantage_eval.sh [run_name] [gpu_id,gpu_id]
# Defaults to sd_math_fastdllm_L512_advantage_17555105 and GPUs 0,1.
set -e
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1  # model is already cached locally -- skip the huggingface.co HEAD check
                          # that hangs/retries on slow network links

RUN_NAME=${1:-sd_math_fastdllm_L512_advantage_17555105}
GPU_LIST=${2:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=30041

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
  echo "================ MATH-500 | ${RUN_NAME} ck${STEP} | thr=${THR} | L=512 advantage (no length penalty) ================"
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
