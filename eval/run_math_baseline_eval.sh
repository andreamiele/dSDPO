#!/bin/bash
# Baseline accuracy-vs-NFE sweep for the raw GSAI-ML/LLaDA-8B-Instruct model on MATH-500,
# BEFORE any self-distill LoRA adapter is applied on top of it. No --checkpoint_path: this
# evaluates the plain instruct model, no adapter.
#
# Cross-canvas: evaluated separately at gen_length 128, 256, AND 512 (block_length=32
# throughout -- 4/8/16 blocks respectively), same convention as run_humaneval_baseline_eval.sh /
# run_mbpp_baseline_eval.sh. Threshold grid is 0.6-0.99 (6 values), matching every other MATH
# eval script in this repo (not code's 0.5-0.99 7-value grid).
#
# L=512 reuses the existing base_L512_probe run tag (already has a full 6-threshold grid from
# run_math_L512_probe.sh -- see plots_fastdllm_math.ipynb's `baseline_L512 = load("base_L512_probe")`)
# instead of a fresh base_L512 dir, so this script's idempotency check finds it already done and
# skips straight to L=128/L=256 without wasting GPU time re-running L=512. New output dirs
# (base_L128/base_L256) match the base_L512_probe naming pattern minus "_probe" (this is a plain
# baseline sweep, not the original length-distribution probe).
#
# Idempotent: skips any thr dir that already has NUM_GPUS *_generations.json files, so a job
# that hits the walltime can just be resubmitted.
#
# Usage:
#   ./run_math_baseline_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

MODEL=GSAI-ML/LLaDA-8B-Instruct
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29522

# Only pin CUDA_VISIBLE_DEVICES for local workstation runs -- under SLURM, --gres=gpu already
# restricts/manages this job's GPU visibility (same convention as run_humaneval_baseline_eval.sh and
# eval_dparallel_sweep.sbatch). $GPU_LIST is still used for NUM_GPUS's count either way.
if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

CANVASES=(128 256 512)
THRESHOLDS=(0.6 0.7 0.8 0.9 0.95 0.99)

run_tag_for () {  # $1=canvas
  if [ "$1" -eq 512 ]; then echo "base_L512_probe"; else echo "base_L$1"; fi
}

run_eval () {  # $1=canvas  $2=thr
  local CANVAS="$1" THR="$2"
  local RUN_TAG; RUN_TAG=$(run_tag_for "$CANVAS")
  local OUT="eval_results/fastdllm_math/${RUN_TAG}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  # Larger canvas -> larger per-sample activation footprint; match the batch_size=4-at-L512
  # precedent from run_math_L512_probe.sh / run_humaneval_baseline_eval.sh to avoid OOM.
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ MATH-500 | ${MODEL} (baseline) | thr=${THR} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset math --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
}

for CANVAS in "${CANVASES[@]}"; do
  for THR in "${THRESHOLDS[@]}"; do
    run_eval "$CANVAS" "$THR"
  done
done

echo "==== accuracy / effective-tokens summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parse_and_get_acc import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_math/base_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "MATH-500 baseline (raw LLaDA-8B-Instruct) cross-canvas eval complete."
