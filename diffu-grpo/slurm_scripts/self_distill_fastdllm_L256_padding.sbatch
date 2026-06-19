#!/bin/bash
#SBATCH --job-name=sd_fastdllm_L256_padding
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --gres=gpu:2
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --time=7-00:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Repeat of the L=256 robust run 186720 with the SINGLE change sd_include_padding: true -- distill
# the whole canvas (content + EOS + pad/EOT) instead of masking post-EOS padding. Tests whether the
# length-ratcheting (186720: completion_length 227->254) is caused by the masked-padding asymmetry
# (content reinforced, stop not). teacher_reg none (no trust-region). Watch completion_length: if
# the fix works it should NOT climb to ~254, and the eval length-CV should recover from 186720's 0.066.
cd ~/dSDPO/diffu-grpo

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

ARTIFACT_DIR=/nvmestore/mjazbec/dSDPO
mkdir -p "$ARTIFACT_DIR"/hf_cache "$ARTIFACT_DIR"/checkpoints "$ARTIFACT_DIR"/wandb
export HF_HOME="$ARTIFACT_DIR/hf_cache"
export LOGDIR="$ARTIFACT_DIR/checkpoints"
export WANDB_DIR="$ARTIFACT_DIR/wandb"
export WANDB_PROJECT=dSDPO-self-distill

export CONFIG=slurm_scripts/self_distill_fastdllm_L256_padding.yaml
export RUN_PREFIX=sd_gsm8k_fastdllm_L256_padding

bash run_self_distill.sh
