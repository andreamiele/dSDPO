#!/bin/bash
#SBATCH --job-name=sd_fastdllm_L256_noeos
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --gres=gpu:2
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --time=7-00:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Repeat of the L=256 robust run 186720 with the SINGLE change sd_exclude_eos: true -- drops the
# first-EOS position from the SD loss (completion_mask: < eos_idx). Tests whether the sharp,
# near-deterministic EOS commitment was over-distilled into a collapsed stopping distribution
# (186720: effective-length CV ~0.07, ~227 tokens for every problem). Watch train/nfe and, after
# checkpoints, the effective-length CV vs 186720.
cd ~/dSDPO/diffu-grpo

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

ARTIFACT_DIR=/nvmestore/mjazbec/dSDPO
mkdir -p "$ARTIFACT_DIR"/hf_cache "$ARTIFACT_DIR"/checkpoints "$ARTIFACT_DIR"/wandb
export HF_HOME="$ARTIFACT_DIR/hf_cache"
export LOGDIR="$ARTIFACT_DIR/checkpoints"
export WANDB_DIR="$ARTIFACT_DIR/wandb"
export WANDB_PROJECT=dSDPO-self-distill

export CONFIG=slurm_scripts/self_distill_fastdllm_L256_noeos.yaml
export RUN_PREFIX=sd_gsm8k_fastdllm_L256_noeos

bash run_self_distill.sh
