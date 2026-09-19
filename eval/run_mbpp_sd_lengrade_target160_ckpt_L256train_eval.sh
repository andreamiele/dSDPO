#!/bin/bash
# fast_dllm threshold sweep for the length-graded code self-distillation checkpoints (trained on
# KodCode via diffu-grpo/slurm_scripts/self_distill_fastdllm_L256_code_lengrade_target160.yaml /
# dsdpo_fast_sd_code_lengrade_target160_L256.sbatch, L=256 canvas, sd_length_penalty=1.0,
# sd_length_target=160 -- the ONLY change vs the naive run this is a length-graded variant of),
# evaluated on the held-out MBPP benchmark (sanitized test split, 257 problems, never trained on).
# This is the MBPP companion to run_humaneval_sd_lengrade_target160_ckpt_L256train_eval.sh -- same
# checkpoints, same RUNDIR, different benchmark. Same convention as
# run_mbpp_sd_ckpt_L256train_eval.sh (the naive run's MBPP eval), just pointed at this run.
#
# RUNDIR points at 21047839, a fresh independent retrain of this exact config (NOT the original
# 19562328 run) -- 19562328 used save_steps=250 with save_total_limit=11, which rotated
# checkpoint-500/1000/1500 off disk before slower evals (LiveCodeBench) could reach them; 21047839
# uses the checkpoint-retention fix from commit be30d54 (save_steps 250->500) so those early
# checkpoints survive. 19562328's own eval_results (ck2000/2500/3000/3500, real data already
# scored) are untouched under their old "..._19562328_..." directory names -- this script now
# writes new results under "..._21047839_..." instead, so the two runs' data don't collide/mix.
#
# Cross-canvas: each checkpoint is evaluated separately at gen_length 128, 256, AND 512
# (block_length=32 throughout -- 4/8/16 blocks respectively), same convention as the naive run's
# eval scripts: this run was trained at L=256, so 128/512 test whether it generalizes to a
# shorter/longer canvas than it saw in training. Output dirs are kept separate per canvas
# (..._ck<step>_L<canvas>/thr<thr>/) so none of the three collide.
#
# Base model is the plain instruct checkpoint (GSAI-ML/LLaDA-8B-Instruct) + LoRA adapter.
#
# Usage:
#   ./run_mbpp_sd_lengrade_target160_ckpt_L256train_eval.sh [gpu_id,gpu_id]
# RUNDIR is hardcoded to where this specific run's checkpoints actually live on scicore.
set -e
cd "$(dirname "$0")"

RUNDIR=/scicore/home/rothvo/xu0005/dSDPO/checkpoints/sd_code_fastdllm_L256_lengrade_target160_21047839
RUN_NAME=$(basename "$RUNDIR")
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29821

# Only pin CUDA_VISIBLE_DEVICES for local workstation runs, where you're manually picking free GPU
# ids. Under SLURM, --gres=gpu already restricts/manages this job's GPU visibility -- clobbering it
# with a hardcoded/passed-in device list can point the job at GPUs allocated to someone else's job
# (same convention as run_mbpp_sd_ckpt_L256train_eval.sh). $GPU_LIST is still used for NUM_GPUS's
# count either way.
if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

MODEL=GSAI-ML/LLaDA-8B-Instruct
CHECKPOINTS=(500 1000 1500)  # ONLY the checkpoints this retrain exists to recover -- ck2000+
                              # already have real eval data under 19562328's directory name, and
                              # RUN_NAME here resolves to 21047839's (no existing generations to
                              # match against), so including them would redundantly re-run the
                              # full sweep instead of being skipped as "already done"
CANVASES=(128 256 512)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

if [ ! -d "$RUNDIR" ]; then
  echo "RUNDIR not found: $RUNDIR"
  exit 1
fi

run_eval () {  # $1=ckpt_dir  $2=ckpt_step  $3=canvas  $4=thr
  local CKPT="$1" STEP="$2" CANVAS="$3" THR="$4"
  local OUT="eval_results/fastdllm_code/mbpp_${RUN_NAME}_ck${STEP}_L${CANVAS}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- ck${STEP} L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  # Larger canvas -> larger per-sample activation footprint; match the batch_size=4-at-L512
  # precedent from run_mbpp_sd_ckpt_L256train_eval.sh to avoid OOM.
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ MBPP | ${RUN_NAME} ck${STEP} | thr=${THR} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset mbpp --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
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

echo "==== pass@1 / NFE summary ===="
# NOTE: parse_and_get_acc.py's aggregate_results has NO mbpp branch -- use parser_json.py's
# parse_mbpp_answers-backed aggregate_results instead (extracts the code, appends the MBPP
# assert-based test_list, and executes it).
python3 - <<PYEOF
import glob, json
import numpy as np
from parser_json import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_code/mbpp_${RUN_NAME}_ck*_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d, save_detailed=False)
PYEOF
echo "MBPP ${RUN_NAME} eval complete."
