#!/bin/bash
# Baseline accuracy-vs-NFE sweep for the merged WD1 Sudoku checkpoint, using fast_dllm
# confidence-threshold decoding -- NOT WD1's own paper protocol (see
# run_sudoku_wd1_paper_match_local_test.sh for that: fixed-step low_confidence,
# diffusion_steps=gen_length//2). This sweep is the fast_dllm operating-point frontier for the
# same checkpoint, same role run_countdown_espo_baseline_eval.sh / run_sudoku_gdsd_baseline_eval.sh
# play for their own checkpoints.
#
# Cross-canvas: gen_length 128/256/512, block_length=32 throughout (-> 4/8/16 blocks). Threshold
# grid matches run_sudoku_gdsd_baseline_eval.sh's own convention (0.5-0.95, no 0.99) so results
# stay directly comparable to the existing GDSD sudoku baseline.
#
# PRECONDITION: the merged WD1 checkpoint must already exist at
# /scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/wd1_sudoku_2500_llada -- a single-stage
# merge of diffusion-reasoning/sudoku-wll-neg-pos-2500 onto raw GSAI-ML/LLaDA-8B-Instruct (no SFT
# chain -- see run_sudoku_wd1_paper_match_local_test.sh's header for why, and for the important
# caveat that this checkpoint's own real ceiling is ~25%/23% @256/512, not the paper's 76%/63%
# headline number, which comes from a more-trained checkpoint that isn't publicly released).
# Merge locally via diffu-grpo/merge_lora_checkpoint.py and transfer the resulting directory to
# this path on scicore.
#
# Usage:
#   ./run_sudoku_wd1_baseline_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29733

if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

MODEL=/scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/wd1_sudoku_2500_llada
CANVASES=(128 256 512)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95)

if [ ! -d "$MODEL" ]; then
  echo "Merged checkpoint not found: $MODEL"
  echo "(merge locally via diffu-grpo/merge_lora_checkpoint.py --lora_path diffusion-reasoning/sudoku-wll-neg-pos-2500, then transfer to scicore, or edit MODEL)"
  exit 1
fi

run_eval () {  # $1=canvas  $2=thr
  local CANVAS="$1" THR="$2"
  local RUN_TAG="wd1_sudoku_2500_baseline_L${CANVAS}"
  local OUT="eval_results/fastdllm_sudoku/${RUN_TAG}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  echo "================ Sudoku | WD1 (sudoku-wll-neg-pos-2500) | thr=${THR} | L=${CANVAS} ================"
  env "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset sudoku --batch_size 8 --gen_length "$CANVAS" --block_length 32 \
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

for d in sorted(glob.glob("eval_results/fastdllm_sudoku/wd1_sudoku_2500_baseline_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "Sudoku WD1 (sudoku-wll-neg-pos-2500) baseline eval complete."
