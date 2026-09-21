#!/bin/bash
# dParallel (Zigeng/dParallel-LLaDA-8B-instruct) eval on GSM8K with the SAME confidence-threshold
# (fast_dllm) decoder as our baseline/distilled models -> apples-to-apples accuracy-vs-NFE Pareto.
# Cross-canvas: gen_length 128/256/512, block_length=32 throughout, same convention as
# run_humaneval_baseline_eval.sh / run_mbpp_dparallel_confidence_eval.sh.
#
# NOTE: this supersedes the single-canvas (L=256 only) version originally run on UvA IVI/delta
# (slurm_scripts/eval_dparallel_sweep.sbatch, output eval_results/fastdllm/dparallel/thr<thr>,
# flat, no canvas suffix). To keep the directory scheme consistent with the cross-canvas MBPP/
# HumanEval/HumanEval+ scripts below, this writes to eval_results/fastdllm/dparallel_L<canvas>/
# thr<thr> instead -- the L=256 UvA data under the old flat path does NOT automatically merge with
# this; move/symlink it into dparallel_L256/ first if you want to keep it, or just rerun L=256 here.
#
# THRESHOLDS originally started at 0.7 (skipping the usual 0.5/0.6): dParallel is ultra-low-
# entropy, so low confidence thresholds commit far too aggressively and can degenerate -- the
# original UvA smoke test found thr=0.5 -> NFE 21, repetitive/degenerate output, 27% acc. Now
# extended to the full 0.5-0.99 grid used elsewhere (MATH/MBPP/HumanEval): 0.6 and 0.99 fill in
# the previously-missing ends, and 0.5 is re-included to confirm the old degeneracy finding still
# holds under this cross-canvas script (rather than assuming it from the single-canvas UvA run).
#
# Idempotent: skips any thr dir that already has NUM_GPUS *_generations.json files, so a job that
# hits the walltime can just be resubmitted.
#
# Usage:
#   ./run_gsm8k_dparallel_confidence_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

MODEL=Zigeng/dParallel-LLaDA-8B-instruct
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

CANVASES=(128 256 512)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

run_eval () {  # $1=canvas  $2=thr
  local CANVAS="$1" THR="$2"
  local RUN_TAG="dparallel_L${CANVAS}"
  local OUT="eval_results/fastdllm/${RUN_TAG}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ GSM8K | dParallel | fast_dllm thr=${THR} | L=${CANVAS} ================"
  env "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset gsm8k --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
}

for CANVAS in "${CANVASES[@]}"; do
  for THR in "${THRESHOLDS[@]}"; do
    run_eval "$CANVAS" "$THR"
  done
done

echo "==== accuracy / NFE summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parse_and_get_acc import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm/dparallel_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "GSM8K dParallel confidence-threshold eval complete."
