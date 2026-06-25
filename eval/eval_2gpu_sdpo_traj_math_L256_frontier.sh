#!/bin/bash
# Frontier eval for sdpo_traj_math_fastdllm_L256.yaml (Math500 training, L=256, fast_dllm).
# Mirrors eval_2gpu_sdpo_traj_L256_frontier.sh (the gsm8k L=256 frontier sweep), just pointed at
# the math run's checkpoint dir and --dataset math (evals on HuggingFaceH4/MATH-500 test split,
# see eval/math500.py).
#
# Checkpoint lives on a different machine than this eval was authored on -- run this script FROM
# THAT MACHINE (or after syncing CKPT_BASE there). Checkpoint numbers are auto-discovered from
# whatever checkpoint-* subdirs save_total_limit actually kept, instead of hardcoding 2000/3736
# like the gsm8k version (the math run's save schedule/step count may differ).

set -e

CKPT_BASE=/users/staff/dmi-dmi/xu0005/dSDPO/diffu-grpo/checkpoints/sdpo_traj_math_fastdllm_2gpu_20260624_122025
THRESHOLDS=(0.6 0.7 0.8 0.9 0.95 0.99)
PORT=29413

CKPTS=($(ls -d "${CKPT_BASE}"/checkpoint-* 2>/dev/null | xargs -n1 basename | sed 's/checkpoint-//' | sort -n))
if [ ${#CKPTS[@]} -eq 0 ]; then
  echo "No checkpoint-* subdirs found under ${CKPT_BASE}" >&2
  exit 1
fi
echo "Found checkpoints: ${CKPTS[*]}"

for ckpt in "${CKPTS[@]}"; do
  for thr in "${THRESHOLDS[@]}"; do
    OUT="eval_results/fastdllm/sdpoMathL256_ckpt${ckpt}/thr${thr}"
    mkdir -p "$OUT"
    echo "================ SDPO-traj math (L256-trained) ckpt-${ckpt} | thr=${thr} | L=256 ================"
    CUDA_VISIBLE_DEVICES=0,1 torchrun \
      --nproc_per_node 2 \
      --master_port $PORT \
      eval.py \
      --dataset math \
      --batch_size 16 \
      --gen_length 256 \
      --block_length 32 \
      --remasking fast_dllm \
      --threshold "$thr" \
      --model_path GSAI-ML/LLaDA-8B-Instruct \
      --checkpoint_path "${CKPT_BASE}/checkpoint-${ckpt}" \
      --output_dir "$OUT"
  done
done

echo "Done. Aggregate with: python parse_and_get_acc.py --directory eval_results/fastdllm/sdpoMathL256_ckpt<N>/thr<T>"
