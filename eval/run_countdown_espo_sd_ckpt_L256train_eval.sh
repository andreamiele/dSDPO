#!/bin/bash
# fast_dllm threshold sweep for self-distilled LoRA checkpoints from the L=256 countdown ESPO SD
# run (diffu-grpo/slurm_scripts/self_distill_fastdllm_countdown_espo_L256.yaml /
# dsdpo_fast_sd_countdown_espo_L256.sbatch), evaluated on top of the SAME base checkpoint the LoRA
# adapter was trained from: GSAI-ML/ESPO-Countdown (a LoRA on GSAI-ML/LLaDA-8B-Instruct) merged
# into a single full-FT checkpoint via merge_lora_checkpoint.py / merge_espo_countdown.sbatch, at
# /scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_countdown_llada.
#
# Cross-canvas: each checkpoint is evaluated separately at gen_length 128, 256, AND 512
# (block_length=32 throughout -- 4/8/16 blocks respectively), same protocol as
# run_countdown_gdsd_sd_ckpt_L256train_eval.sh. This run was trained at L=256, so the 128/512
# passes test whether it generalizes to a shorter/longer canvas than it saw in training. Output
# dirs are kept separate per canvas (..._ck<step>_L<canvas>/thr<thr>/) so none of the three collide.
#
# Thresholds 0.995/0.999/0.9995/0.9999 (beyond the original 0.5-0.99 grid) push toward the
# fully-sequential limit -- generation_unified.py's fast_dllm path always force-unmasks at least
# the single highest-confidence token per step even below threshold, so thres -> 1 asymptotically
# approaches one-token-per-step decoding. Added to see whether accuracy keeps rising toward the
# ESPO paper's own Countdown numbers as decoding gets more sequential (same extension already
# applied to the pre-SD baseline in run_countdown_espo_baseline_eval.sh).
#
# max_steps=4000 / save_steps=500 in the training config, so checkpoints 500..4000 should all be
# on disk (save_total_limit=10 keeps all 8).
#
# Usage:
#   ./run_countdown_espo_sd_ckpt_L256train_eval.sh [run_name] [gpu_id,gpu_id]
# Defaults to sd_countdown_espo_fastdllm_L256_21967227 and GPUs 0,1.
set -e
cd "$(dirname "$0")"

RUN_NAME=${1:-sd_countdown_espo_fastdllm_L256_21967227}
GPU_LIST=${2:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=30062

# Only pin CUDA_VISIBLE_DEVICES for local workstation runs -- under SLURM, --gres=gpu already
# restricts this job's GPU visibility (same convention as run_countdown_gdsd_sd_ckpt_L128train_eval.sh).
if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

RUNDIR=/scicore/home/rothvo/xu0005/dSDPO/checkpoints/$RUN_NAME
MODEL=/scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_countdown_llada
CHECKPOINTS=(1000 1500 2000 2500)
CANVASES=(128 256 512)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99 0.995 0.999 0.9995 0.9999)

if [ ! -d "$RUNDIR" ]; then
  echo "RUNDIR not found: $RUNDIR"
  echo "(training writes to \$ARTIFACT_DIR/checkpoints/\$RUN_NAME per dsdpo_fast_sd_countdown_espo_L256.sbatch -- check the run name/ARTIFACT_DIR, or edit RUNDIR)"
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
echo "Countdown ${RUN_NAME} eval complete."
