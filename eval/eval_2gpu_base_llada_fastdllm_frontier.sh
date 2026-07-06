#!/bin/bash
# Base LLaDA-8B-Instruct (no SDPO/GRPO fine-tuning) accuracy-vs-NFE frontier under fast_dllm
# decoding. Same gen_length/block_length/threshold sweep as the fine-tuned frontier scripts
# (e.g. eval_2gpu_sdpo_traj_L256_frontier.sh) so results are directly comparable -- this is
# the "before training" reference point.
#
# No --checkpoint_path is passed: eval.py defaults checkpoint_path to "" and skips the PEFT
# load, so --model_path is evaluated as-is.

set -e

THRESHOLDS=(0.1 0.3 0.5 0.6 0.7 0.8 0.9 0.95 0.99)
PORT=29414

for thr in "${THRESHOLDS[@]}"; do
  OUT="eval_results/fastdllm/baseline/thr${thr}"
  mkdir -p "$OUT"
  echo "================ base LLaDA-8B-Instruct | thr=${thr} | L=256 ================"
  CUDA_VISIBLE_DEVICES=0,1 torchrun \
    --nproc_per_node 2 \
    --master_port $PORT \
    eval.py \
    --dataset gsm8k \
    --batch_size 8 \
    --gen_length 256 \
    --block_length 32 \
    --remasking fast_dllm \
    --threshold "$thr" \
    --model_path GSAI-ML/LLaDA-8B-Instruct \
    --output_dir "$OUT"
done

echo "Done. Aggregate with: python parse_and_get_acc.py --directory eval_results/fastdllm/baseline/thr<T>"
