#!/bin/bash
# fast_dllm threshold sweep for self-distilled LoRA checkpoints from the countdown GDSD SD run
# (diffu-grpo/slurm_scripts/self_distill_fastdllm_countdown_gdsd.yaml /
# self_distill_fastdllm_countdown_gdsd_local.sh), evaluated on top of the SAME base checkpoint
# (diffusion-reasoning/gdsd_countdown_llada) the LoRA adapter was trained from. Same thresholds
# and L=128/block=32 as run_countdown_gdsd_baseline_eval.sh so the two are directly comparable
# in eval/plots_fastdllm_countdown.ipynb (load("<run_tag>") + frontier(...)).
#
# Usage:
#   ./run_countdown_gdsd_sd_ckpt_eval.sh [run_name] [gpu_id,gpu_id]
# Defaults to sd_countdown_gdsd_fastdllm_20260722_161140 and GPUs 0,1.
set -e
cd "$(dirname "$0")"

RUN_NAME=${1:-sd_countdown_gdsd_fastdllm_20260722_161140}
GPU_LIST=${2:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29714

RUNDIR=../diffu-grpo/checkpoints/$RUN_NAME
MODEL=diffusion-reasoning/gdsd_countdown_llada
CHECKPOINTS=(1000)  # add 1000/1500/... here as later checkpoints land
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

if [ ! -d "$RUNDIR" ]; then
  echo "RUNDIR not found: $RUNDIR"
  echo "(if the checkpoints live on a different machine, copy diffu-grpo/checkpoints/$RUN_NAME here first, or edit RUNDIR)"
  exit 1
fi

run_eval () {  # $1=ckpt_dir  $2=ckpt_step  $3=thr
  local CKPT="$1" STEP="$2" THR="$3"
  local OUT="eval_results/fastdllm_countdown/${RUN_NAME}_ck${STEP}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- ck${STEP} thr=${THR} already done, skipping ----"; return 0
  fi
  echo "================ Countdown | ${RUN_NAME} ck${STEP} | thr=${THR} | L=128 ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset countdown --batch_size 8 --gen_length 128 --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --checkpoint_path "$CKPT" --output_dir "$OUT"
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

echo "==== accuracy / NFE summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parse_and_get_acc import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_countdown/${RUN_NAME}_ck*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "Countdown ${RUN_NAME} eval complete."
