#!/bin/bash
# dParallel (Zigeng/dParallel-LLaDA-8B-instruct) eval on LiveCodeBench (release_v5 subset,
# dataset/livecodebench_release_v5_subset.jsonl) with the SAME confidence-threshold (fast_dllm)
# decoder and threshold/canvas grid as the baseline and SD checkpoints already evaluated on this
# benchmark (run_livecodebench_baseline_eval.sh / run_livecodebench_sd_ckpt_L256train_eval.sh /
# run_livecodebench_sd_lengrade_target160_ckpt_L256train_eval.sh) -> apples-to-apples
# accuracy-vs-NFE Pareto. No prior dParallel LiveCodeBench sweep exists in this repo (see
# plots_fastdllm_lcb.ipynb's own caveat: "No dParallel comparison exists for LiveCodeBench");
# this is new, built by analogy to run_mbpp_dparallel_confidence_eval.sh but following
# LiveCodeBench's own directory-naming convention (fastdllm_code subtree, "livecodebench_"
# prefix, parser_json.aggregate_results for the summary -- same as this benchmark's other
# scripts, not parse_and_get_acc).
#
# Cross-canvas: evaluated separately at gen_length 128, 256, AND 512 (block_length=32
# throughout), same convention as run_livecodebench_baseline_eval.sh.
#
# IMPORTANT -- sample size mismatch: dataset/livecodebench_release_v5_subset.jsonl currently
# holds 516 problems (post "Expand LiveCodeBench cache" commit), but every existing
# baseline/naive-checkpoint LiveCodeBench result in eval_results/ was computed against the
# earlier 150-problem version of this same file (confirmed via each result's own "processed"
# count in eval_results/fastdllm_gsm8k/lcb_gsm8k_sudoku_results.json). This job will evaluate
# against the CURRENT 516-problem file, so its numbers are NOT directly comparable to the
# existing baseline/naive curves until those are re-run on the same 516-problem set too --
# same situation as the length-graded checkpoint eval, see that script's header.
#
# Idempotent: skips any thr dir that already has NUM_GPUS *_generations.json files, so a job
# that hits the walltime can just be resubmitted.
#
# Usage:
#   ./run_livecodebench_dparallel_confidence_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

MODEL=Zigeng/dParallel-LLaDA-8B-instruct
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))  # per-job unique, not fixed -- avoids EADDRINUSE when jobs co-locate on one node

if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

CANVASES=(128 256 512)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

run_eval () {  # $1=canvas  $2=thr
  local CANVAS="$1" THR="$2"
  local RUN_TAG="livecodebench_dparallel_L${CANVAS}"
  local OUT="eval_results/fastdllm_code/${RUN_TAG}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  # Larger canvas -> larger per-sample activation footprint; match the batch_size=4-at->256
  # precedent from run_livecodebench_baseline_eval.sh / run_mbpp_dparallel_confidence_eval.sh.
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ LiveCodeBench | dParallel | fast_dllm thr=${THR} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset livecodebench --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
}

for CANVAS in "${CANVASES[@]}"; do
  for THR in "${THRESHOLDS[@]}"; do
    run_eval "$CANVAS" "$THR"
  done
done

echo "==== pass@1 / NFE summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parser_json import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_code/livecodebench_dparallel_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "LiveCodeBench dParallel confidence-threshold eval complete."
