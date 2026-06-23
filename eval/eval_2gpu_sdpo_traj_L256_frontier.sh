#!/bin/bash
# Priority-2 follow-up to plots_sdpo_traj_frontier.ipynb: test whether training at L=256
# (run sdpo_traj_gsm8k_fastdllm_L256_2gpu_20260619_173537, see sdpo_traj_fastdllm_L256.yaml)
# actually fixes the "compression" artifact suspected of run 186705 (L=128 training): does the
# model's effective output length recover from ~186 tok toward the base model's ~212 tok, and
# does that change accuracy at matched NFE?
#
# Eval is at gen_length=256 (the SAME canvas this checkpoint was trained on -- apples-to-apples
# with its own training, unlike the L=128-trained checkpoint which had to extrapolate to L=256).

set -e

CKPT_BASE=/users/staff/dmi-dmi/xu0005/dSDPO/diffu-grpo/checkpoints/sdpo_traj_gsm8k_fastdllm_L256_2gpu_20260619_173537
# THRESHOLDS=(0.6 0.7 0.8 0.9 0.95 0.99)  # already running/done -- don't requeue
THRESHOLDS=(0.1 0.3 0.5)  # cheap-end extension, to match eval_fastdllm_baseline_lowthr.sbatch
CKPTS=(2000 3736)
PORT=29412

for ckpt in "${CKPTS[@]}"; do
  for thr in "${THRESHOLDS[@]}"; do
    OUT="eval_results/fastdllm/sdpoL256_ckpt${ckpt}/thr${thr}"
    mkdir -p "$OUT"
    echo "================ SDPO-traj (L256-trained) ckpt-${ckpt} | thr=${thr} | L=256 ================"
    CUDA_VISIBLE_DEVICES=3,5 torchrun \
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
      --checkpoint_path "${CKPT_BASE}/checkpoint-${ckpt}" \
      --output_dir "$OUT"
  done
done

echo "Done. Re-run the Priority-2 cells in plots_sdpo_traj_frontier.ipynb to visualize."
