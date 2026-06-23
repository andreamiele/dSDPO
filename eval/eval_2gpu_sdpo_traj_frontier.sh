#!/bin/bash
# Priority-1 follow-up to plots_sdpo.ipynb: complete the SDPO-trajectory (run 186705,
# L=128 training) accuracy-vs-NFE frontier. The notebook only had thr {0.7,0.8,0.9} for
# ckpt-2000; this sweeps the full threshold range for BOTH ckpt-2000 (mid, ~epoch 0.54)
# and ckpt-3736 (final, epoch 1.0) so we can also check for end-of-training degradation
# (the way 185251 final-3736 degraded in plots.ipynb).
#
# Eval is at gen_length=256 (held-out frontier setting), fast_dllm decoding, same as the
# base/d1-GRPO frontier already in eval_results/fastdllm/{baseline,grpo185655_ckpt3736}.

set -e

CKPT_BASE=/users/staff/dmi-dmi/xu0005/d1/diffu-grpo/checkpoints/sdpo_traj_gsm8k_fastdllm_2gpu_20260619_161018
# THRESHOLDS=(0.6 0.7 0.8 0.9 0.95 0.99)  # already running/done -- don't requeue
THRESHOLDS=(0.1 0.3 0.5)  # cheap-end extension, to match eval_fastdllm_baseline_lowthr.sbatch
CKPTS=(2000 3736)
PORT=29411

for ckpt in "${CKPTS[@]}"; do
  for thr in "${THRESHOLDS[@]}"; do
    OUT="eval_results/fastdllm/sdpo186705_ckpt${ckpt}/thr${thr}"
    mkdir -p "$OUT"
    echo "================ SDPO-traj ckpt-${ckpt} | thr=${thr} | L=256 ================"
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
      --checkpoint_path "${CKPT_BASE}/checkpoint-${ckpt}" \
      --output_dir "$OUT"
  done
done

echo "Done. Open eval/plots_sdpo_traj_frontier.ipynb to visualize."
