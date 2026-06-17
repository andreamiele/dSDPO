#!/bin/bash
#SBATCH --job-name=sd_fastdllm_L256
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --gres=gpu:2
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --time=7-00:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Repeat of the fast_dllm run 186544 with max_completion_length: 256 (vs 128) -- matches the
# eval length and removes the L=128 truncation that compressed GSM8K CoTs (base model ~210 tok).
# Only change is the completion length; everything else (JSD, no trust-region, fast_dllm thr0.9,
# sd_per_rollout_t=false, batch/group structure) is identical to 186544. 48GB GPUs -> fits at
# batch 4 with no gradient checkpointing / no generation_batch_size change.
cd ~/dSDPO/diffu-grpo

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

ARTIFACT_DIR=/nvmestore/mjazbec/dSDPO
mkdir -p "$ARTIFACT_DIR"/hf_cache "$ARTIFACT_DIR"/checkpoints "$ARTIFACT_DIR"/wandb
export HF_HOME="$ARTIFACT_DIR/hf_cache"
export LOGDIR="$ARTIFACT_DIR/checkpoints"
export WANDB_DIR="$ARTIFACT_DIR/wandb"
export WANDB_PROJECT=dSDPO-self-distill

export CONFIG=slurm_scripts/self_distill_fastdllm_L256.yaml
export RUN_PREFIX=sd_gsm8k_fastdllm_L256robust
# Robust (eval-matched) numeric correctness reward -- required at L=256, where the model writes
# verbose answers ("142 questions per day", "$117") that the strict exact-match reward scored 0.
export SD_ROBUST_CORRECTNESS=1

bash run_self_distill.sh
