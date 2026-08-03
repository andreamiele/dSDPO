#!/bin/bash
# dParallel (Zigeng/dParallel-LLaDA-8B-instruct) eval on MBPP (sanitized test split) with the SAME
# confidence-threshold (fast_dllm) decoder and threshold/canvas grid as the baseline and SD
# checkpoints already evaluated on this benchmark (run_mbpp_baseline_eval.sh /
# run_mbpp_sd_ckpt_L256train_eval.sh) -> apples-to-apples accuracy-vs-NFE Pareto. No prior dParallel
# MBPP sweep exists in this repo; this is new, built by analogy to the GSM8K/MATH-500 dParallel
# scripts but following the code-benchmark cross-canvas convention.
#
# Cross-canvas: evaluated separately at gen_length 128, 256, AND 512 (block_length=32 throughout),
# same convention as run_mbpp_baseline_eval.sh -- lets this overlay directly onto all three panels
# of eval/plots_fastdllm_mbpp.ipynb's cross-canvas figure.
#
# THRESHOLDS keep the full 0.5-0.99 baseline/SD grid (not narrowed to 0.7+ like the GSM8K dParallel
# sweep) since there is no evidence yet that dParallel degenerates at low confidence on code tasks --
# but the GSM8K precedent (thr=0.5 -> NFE 21, degenerate/repetitive output) is a known failure mode
# for this model, so watch the low-threshold points here for the same signature before trusting them.
#
# Idempotent: skips any thr dir that already has NUM_GPUS *_generations.json files, so a job that
# hits the walltime can just be resubmitted.
#
# Usage:
#   ./run_mbpp_dparallel_confidence_eval.sh [gpu_id,gpu_id]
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

# Pre-fetch the model as a SINGLE process before the multi-rank torchrun sweep below -- see the
# race-condition note in run_gsm8k_dparallel_confidence_eval.sh. No-op if already cached.
echo "==== pre-fetching $MODEL (single process) ===="
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')"

run_eval () {  # $1=canvas  $2=thr
  local CANVAS="$1" THR="$2"
  local RUN_TAG="mbpp_dparallel_L${CANVAS}"
  local OUT="eval_results/fastdllm_code/${RUN_TAG}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ MBPP | dParallel | fast_dllm thr=${THR} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset mbpp --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
}

for CANVAS in "${CANVASES[@]}"; do
  for THR in "${THRESHOLDS[@]}"; do
    run_eval "$CANVAS" "$THR"
  done
done

echo "==== pass@1 / NFE summary ===="
# NOTE: parse_and_get_acc.py's aggregate_results has NO mbpp branch -- use parser_json.py instead
# (same convention as run_mbpp_baseline_eval.sh / run_mbpp_sd_ckpt_L256train_eval.sh).
python3 - <<PYEOF
import glob, json
import numpy as np
from parser_json import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_code/mbpp_dparallel_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d, save_detailed=False)
PYEOF
echo "MBPP dParallel confidence-threshold eval complete."
