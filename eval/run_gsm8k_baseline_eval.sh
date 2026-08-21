#!/bin/bash
# Cross-canvas accuracy-vs-NFE sweep for the raw GSAI-ML/LLaDA-8B-Instruct model on GSM8K,
# BEFORE any self-distill LoRA adapter is applied on top of it. No --checkpoint_path: this
# evaluates the plain instruct model, no adapter. Companion to
# run_gsm8k_dparallel_confidence_eval.sh's dparallel_L128/L256/L512 sweep, which is already fully
# cross-canvas -- this baseline was previously L=256-only (see final_results.ipynb's note: "no
# L=128/L=512 baseline sweep exists for GSM8K"), so GSM8K's baseline curve only ever appeared in
# the L=256 column of any cross-canvas comparison. This fills that gap.
#
# Only sweeps L=128/L=512 -- L=256 already has a full 9-threshold "baseline" run
# (0.1/0.3/0.5/0.6/0.7/0.8/0.9/0.95/0.99, loaded everywhere as `load("baseline", "fastdllm")`),
# but that data isn't necessarily present under eval_results/ wherever this script actually runs
# (eval_results/ is gitignored, so it doesn't travel with the repo across machines/scicore) --
# the usual idempotent skip-check can't be trusted to find it and would otherwise waste GPU time
# re-deriving something we already have elsewhere. So L=256 is deliberately left out of
# CANVASES rather than included-and-hopefully-skipped. New dirs (baseline_L128/baseline_L512)
# use the standard 7-value threshold grid (0.5-0.99), matching every other cross-canvas
# comparison in this repo.
#
# Idempotent: skips any thr dir that already has NUM_GPUS *_generations.json files, so a job
# that hits the walltime can just be resubmitted.
#
# Usage:
#   ./run_gsm8k_baseline_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

MODEL=GSAI-ML/LLaDA-8B-Instruct
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))  # per-job unique, not fixed -- avoids EADDRINUSE when jobs co-locate on one node

# Only pin CUDA_VISIBLE_DEVICES for local workstation runs -- under SLURM, --gres=gpu already
# restricts/manages this job's GPU visibility. $GPU_LIST is still used for NUM_GPUS's count
# either way.
if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

CANVASES=(128 512)  # L=256 deliberately excluded -- see header note
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

run_eval () {  # $1=canvas  $2=thr
  local CANVAS="$1" THR="$2"
  local RUN_TAG="baseline_L${CANVAS}"
  local OUT="eval_results/fastdllm/${RUN_TAG}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  # Larger canvas -> larger per-sample activation footprint; match the batch_size=4-at->256
  # precedent from run_math_baseline_eval.sh / run_mbpp_baseline_eval.sh to avoid OOM.
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ GSM8K | ${MODEL} (baseline) | thr=${THR} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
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

for d in sorted(glob.glob("eval_results/fastdllm/baseline_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "GSM8K baseline (raw LLaDA-8B-Instruct) cross-canvas eval complete."
