#!/bin/bash
# Paper-protocol sanity check for diffusion-reasoning/gdsd_countdown_llada on countdown.
#
# The GDSD paper (arXiv:2605.29398) reports 89.8% (no TLC) / 92.0% (w/ TLC) for LLaDA-8B on
# Countdown at gen_length=128. Their own eval code (local checkout: ~/GDSD/math_eval/eval/eval.py)
# hardcodes remasking="low_confidence" and forces diffusion_steps = gen_length // 2 = 64 -- a
# fixed-step, no-early-exit decode, NOT the fast_dllm confidence-threshold decode swept in
# run_countdown_gdsd_baseline_eval.sh (which only reaches 74.6% at thr=0.99, mean NFE~92).
#
# This script reproduces that exact paper protocol (gen_length=128, block_length=32,
# diffusion_steps=64, remasking=low_confidence -- all eval.py defaults) on the same checkpoint,
# to check whether the gap vs. the paper's number is purely the decode-algorithm difference,
# or whether something else is also contributing.
#
# Usage:
#   ./run_countdown_gdsd_paper_match_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29713

MODEL=diffusion-reasoning/gdsd_countdown_llada
RUN_TAG=gdsd_countdown_baseline_paper_match
OUT="eval_results/fastdllm_countdown/${RUN_TAG}/T64"

mkdir -p "$OUT"
if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
  echo "---- paper-match run already done, skipping ----"
else
  echo "================ Countdown | ${MODEL} | low_confidence T=64 | L=128 ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset countdown --batch_size 8 --gen_length 128 --block_length 32 \
    --diffusion_steps 64 --remasking low_confidence \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
fi

echo "==== accuracy summary ===="
python3 -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"
echo "Countdown ${RUN_TAG} paper-match eval complete."
