#!/bin/bash
# Extends the ESPO countdown SD checkpoint fast_dllm sweep (run_countdown_espo_sd_ckpt_
# L128train_eval.sh / _L256train_eval.sh) with thresholds pushed much closer to 1 than their
# existing 0.5-0.99 grid -- same rationale and mechanism as
# run_countdown_espo_high_threshold_eval.sh (the ESPO pre-SD baseline's own high-threshold
# extension): generation_unified.py's fast_dllm path always force-unmasks at least the single
# highest-confidence token per step even when nothing clears the threshold, so thres -> 1
# asymptotically approaches one-token-per-step decoding -- genuine points on the same
# accuracy-vs-NFE frontier, not a different decode algorithm.
#
# Works for EITHER SD training run (RUN_NAME arg selects which): defaults to
# sd_countdown_espo_fastdllm_L128_21967206 (the L=128-trained run); pass
# sd_countdown_espo_fastdllm_L256_21967227 as $1 for the L=256-trained run.
#
# Writes into the SAME run directories as the original SD sweep
# (eval_results/fastdllm_countdown/${RUN_NAME}_ck<step>_L<canvas>/thr<thr>/) -- just adds new
# thr<thr> subdirs alongside the existing 0.5-0.99 ones, so eval/espo_countdown_compare.ipynb's
# loader (which globs thr*) picks these up automatically, no notebook changes needed.
#
# max_steps=4000 / save_steps=500 in the training config, so checkpoints 500..4000 should all be
# on disk; this sweep only covers 1000/1500/2000/2500, matching the original SD sweep's scope.
#
# Usage:
#   ./run_countdown_espo_sd_ckpt_high_threshold_eval.sh [run_name] [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

RUN_NAME=${1:-sd_countdown_espo_fastdllm_L128_21967206}
GPU_LIST=${2:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=30063

if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

RUNDIR=/scicore/home/rothvo/xu0005/dSDPO/checkpoints/$RUN_NAME
MODEL=/scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_countdown_llada
CHECKPOINTS=(1000 1500 2000 2500)
CANVASES=(128 256 512)
THRESHOLDS=(0.995 0.999 0.9995 0.9999)

if [ ! -d "$RUNDIR" ]; then
  echo "RUNDIR not found: $RUNDIR"
  echo "(training writes to \$ARTIFACT_DIR/checkpoints/\$RUN_NAME -- check the run name/ARTIFACT_DIR, or edit RUNDIR)"
  exit 1
fi
if [ ! -d "$MODEL" ]; then
  echo "Merged base checkpoint not found: $MODEL"
  echo "(run merge_lora_checkpoint.py / slurm_scripts/merge_espo_countdown.sbatch first, or edit MODEL)"
  exit 1
fi

run_eval () {  # $1=ckpt_dir  $2=ckpt_step  $3=canvas  $4=thr
  local CKPT="$1" STEP="$2" CANVAS="$3" THR="$4"
  local OUT="eval_results/fastdllm_countdown/${RUN_NAME}_ck${STEP}_L${CANVAS}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- ck${STEP} L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  echo "================ Countdown | ${RUN_NAME} ck${STEP} | thr=${THR} | L=${CANVAS} ================"
  env "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset countdown --batch_size 8 --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --checkpoint_path "$CKPT" --output_dir "$OUT"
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

echo "==== accuracy / NFE summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parse_and_get_acc import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_countdown/${RUN_NAME}_ck*_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "Countdown ${RUN_NAME} high-threshold eval complete."
