#!/bin/bash
# dParallel (Zigeng/dParallel-LLaDA-8B-instruct) eval on HumanEval with the SAME confidence-
# threshold (fast_dllm) decoder and threshold/canvas grid as the baseline and SD checkpoints
# already evaluated on this benchmark (run_humaneval_baseline_eval.sh /
# run_humaneval_sd_ckpt_L256train_eval.sh) -> apples-to-apples accuracy-vs-NFE Pareto. No prior
# dParallel HumanEval sweep exists in this repo.
#
# Cross-canvas: gen_length 128/256/512, block_length=32 throughout, same convention as
# run_humaneval_baseline_eval.sh -- overlays directly onto eval/plots_fastdllm_humaneval.ipynb's
# cross-canvas figure.
#
# THRESHOLDS keep the full 0.5-0.99 baseline/SD grid -- see the low-threshold-degeneracy caveat in
# run_mbpp_dparallel_confidence_eval.sh (same model, same known GSM8K failure mode to watch for).
#
# Idempotent: skips any thr dir that already has NUM_GPUS *_generations.json files.
#
# Usage:
#   ./run_humaneval_dparallel_confidence_eval.sh [gpu_id,gpu_id]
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
  local RUN_TAG="humaneval_dparallel_L${CANVAS}"
  local OUT="eval_results/fastdllm_code/${RUN_TAG}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ HumanEval | dParallel | fast_dllm thr=${THR} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset humaneval --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
}

for CANVAS in "${CANVASES[@]}"; do
  for THR in "${THRESHOLDS[@]}"; do
    run_eval "$CANVAS" "$THR"
  done
done

echo "==== pass@1 / NFE summary ===="
# NOTE: parse_and_get_acc.py's aggregate_results has NO humaneval branch -- use parser_json.py
# instead (same convention as run_humaneval_baseline_eval.sh).
python3 - <<PYEOF
import glob, json
import numpy as np
from parser_json import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_code/humaneval_dparallel_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d, save_detailed=False)
PYEOF
echo "HumanEval dParallel confidence-threshold eval complete."
