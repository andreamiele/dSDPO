#!/bin/bash
# Paper-protocol sanity check for diffusion-reasoning/gdsd_countdown_llada on countdown at
# gen_length=256.
#
# The GDSD paper (arXiv:2605.29398) reports 84.0% (no TLC) / 80.5% (w/ TLC) for LLaDA-8B on
# Countdown at gen_length=256 (Table 2's Countdown column group -- see
# eval/plots_fastdllm_countdown.ipynb notes for the earlier Sudoku(0)/Countdown misattribution
# this was corrected against). Their own eval code (local checkout:
# ~/GDSD/math_eval/eval/eval.py) hardcodes remasking="low_confidence" and forces
# diffusion_steps = gen_length // 2 = 128 at this length -- a fixed-step, no-early-exit decode,
# NOT the fast_dllm confidence-threshold decode swept in run_countdown_gdsd_baseline_L256_eval.sh.
#
# This script reproduces that exact paper protocol (gen_length=256, block_length=32,
# diffusion_steps=128, remasking=low_confidence -- eval.py defaults except gen_length/steps) on
# the same checkpoint, as a companion sanity check to run_countdown_gdsd_paper_match_eval.sh
# (the L=128/T=64 version).
#
# Usage:
#   ./run_countdown_gdsd_paper_match_L256_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29716

MODEL=diffusion-reasoning/gdsd_countdown_llada
RUN_TAG=gdsd_countdown_baseline_paper_match_L256
OUT="eval_results/fastdllm_countdown/${RUN_TAG}/T128"

mkdir -p "$OUT"
if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
  echo "---- paper-match L=256 run already done, skipping ----"
else
  echo "================ Countdown | ${MODEL} | low_confidence T=128 | L=256 ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset countdown --batch_size 8 --gen_length 256 --block_length 32 \
    --diffusion_steps 128 --remasking low_confidence \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
fi

echo "==== accuracy summary ===="
python3 -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"
echo "Countdown ${RUN_TAG} paper-match eval complete."
