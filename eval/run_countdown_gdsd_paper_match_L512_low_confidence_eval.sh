#!/bin/bash
# Paper-protocol sanity check for diffusion-reasoning/gdsd_countdown_llada on countdown at
# gen_length=512.
#
# The GDSD paper (arXiv:2605.29398) reports 82.8% (no TLC) / 75.0% (w/ TLC) for LLaDA-8B on
# Countdown at gen_length=512 (Table 2's Countdown column group). Their own eval code (local
# checkout: ~/GDSD/math_eval/eval/eval.py) hardcodes remasking="low_confidence" and forces
# diffusion_steps = gen_length // 2 = 256 at this length -- a fixed-step, no-early-exit decode,
# NOT the fast_dllm confidence-threshold decode swept in
# run_countdown_gdsd_baseline_L256_L512_eval.sh.
#
# This script reproduces that exact paper protocol (gen_length=512, block_length=32,
# diffusion_steps=256, remasking=low_confidence -- eval.py defaults except gen_length/steps) on
# the same checkpoint, as a companion sanity check to
# run_countdown_gdsd_paper_match_L128_low_confidence_eval.sh (T=64) and
# run_countdown_gdsd_paper_match_L256_low_confidence_eval.sh (T=128).
#
# Usage:
#   ./run_countdown_gdsd_paper_match_L512_low_confidence_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29719

MODEL=diffusion-reasoning/gdsd_countdown_llada
RUN_TAG=gdsd_countdown_baseline_paper_match_L512
OUT="eval_results/fastdllm_countdown/${RUN_TAG}/T256"

mkdir -p "$OUT"
if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
  echo "---- paper-match L=512 run already done, skipping ----"
else
  echo "================ Countdown | ${MODEL} | low_confidence T=256 | L=512 ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset countdown --batch_size 8 --gen_length 512 --block_length 32 \
    --diffusion_steps 256 --remasking low_confidence \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
fi

echo "==== accuracy summary ===="
python3 -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"
echo "Countdown ${RUN_TAG} paper-match eval complete."
