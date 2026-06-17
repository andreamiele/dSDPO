#!/bin/bash
#SBATCH --job-name=sd_fastdllm_pertrue
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --gres=gpu:2
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --time=7-00:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Ablation TREATMENT arm: identical to the fast_dllm run 186544 / 186685 EXCEPT
# sd_per_rollout_t: true (per-rollout valid-step t-sampling for the SD loss).
# Same seed/data/objective; the only variable is the loss-timestep sampler.
cd ~/dSDPO/diffu-grpo

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

ARTIFACT_DIR=/nvmestore/mjazbec/dSDPO
mkdir -p "$ARTIFACT_DIR"/hf_cache "$ARTIFACT_DIR"/checkpoints "$ARTIFACT_DIR"/wandb
export HF_HOME="$ARTIFACT_DIR/hf_cache"
export LOGDIR="$ARTIFACT_DIR/checkpoints"
export WANDB_DIR="$ARTIFACT_DIR/wandb"
export WANDB_PROJECT=dSDPO-self-distill

export CONFIG=slurm_scripts/self_distill_fastdllm_pertrue.yaml
export RUN_PREFIX=sd_gsm8k_fastdllm_pertrue

bash run_self_distill.sh
