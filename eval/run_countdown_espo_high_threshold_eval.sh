#!/bin/bash
# Extends the ESPO countdown baseline fast_dllm sweep (run_countdown_espo_baseline_eval.sh) with
# thresholds pushed much closer to 1 than its existing 0.5-0.99 grid.
#
# Rationale: at thr=0.99 the mean NFE already sits close to gen_length (e.g. 347/512 at L=512 --
# see espo_countdown_baseline_L512), yet accuracy is still climbing (59-61%, well under the
# ESPO paper's ~80% Countdown number), suggesting the raw ESPO checkpoint is decoding more than
# one token per step even at 0.99 and getting some of those parallel unmasks wrong (it's
# overconfident under fast_dllm's confidence gate, not actually well-calibrated for parallel
# decoding). generation_unified.py's fast_dllm path (_fast_dllm_unmask) always force-unmasks at
# least the single highest-confidence token per step even when nothing clears the threshold, so
# pushing thres -> 1 asymptotically approaches true one-token-per-step (fully sequential) decoding
# WITHOUT switching to a different remasking algorithm -- these are still genuine points on the
# same accuracy-vs-NFE frontier, just at its most-sequential end.
#
# bf16 confidence values still resolve these thresholds distinctly near 1.0 (relative ULP spacing,
# not absolute), so 0.995/0.999/0.9995/0.9999 are all meaningfully different gates, not aliased to
# the same behavior.
#
# Writes into the SAME run directories as run_countdown_espo_baseline_eval.sh
# (eval_results/fastdllm_countdown/espo_countdown_baseline{,_L256,_L512}/thr<thr>/) -- just adds
# new thr<thr> subdirs alongside the existing 0.5-0.99 ones, so eval/espo_countdown_compare.ipynb's
# loader (which globs thr*) picks these up automatically, no notebook changes needed.
#
# PRECONDITION: the merged ESPO base checkpoint must already exist at
# /scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_countdown_llada.
#
# Usage:
#   ./run_countdown_espo_high_threshold_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29725

if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

MODEL=/scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_countdown_llada
CANVASES=(128 256 512)
THRESHOLDS=(0.995 0.999 0.9995 0.9999)

if [ ! -d "$MODEL" ]; then
  echo "Merged base checkpoint not found: $MODEL"
  echo "(run merge_lora_checkpoint.py / slurm_scripts/merge_espo_countdown.sbatch first, or edit MODEL)"
  exit 1
fi

run_eval () {  # $1=canvas  $2=thr
  local CANVAS="$1" THR="$2"
  local RUN_TAG="espo_countdown_baseline"
  if [ "$CANVAS" != "128" ]; then
    RUN_TAG="espo_countdown_baseline_L${CANVAS}"
  fi
  local OUT="eval_results/fastdllm_countdown/${RUN_TAG}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  echo "================ Countdown | ESPO baseline | thr=${THR} | L=${CANVAS} ================"
  env "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset countdown --batch_size 8 --gen_length "$CANVAS" --block_length 32 \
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

for d in sorted(glob.glob("eval_results/fastdllm_countdown/espo_countdown_baseline*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "Countdown ESPO high-threshold eval complete."
