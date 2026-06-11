#!/bin/bash
#SBATCH --job-name=self_distill
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --gres=gpu:2
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --time=7-00:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Change to the diffu-grpo directory: run_self_distill.sh and the accelerate
# config use paths relative to this directory.
cd ~/dSDPO/diffu-grpo

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

# --- Route large artifacts to the NVMe store on ivi-cn033 to spare the home dir ---
# The delta partition has only ivi-cn033, where /nvmestore is local, so the job
# always lands where this storage exists.
ARTIFACT_DIR=/nvmestore/mjazbec/dSDPO
mkdir -p "$ARTIFACT_DIR"/hf_cache "$ARTIFACT_DIR"/checkpoints "$ARTIFACT_DIR"/wandb

export HF_HOME="$ARTIFACT_DIR/hf_cache"    # HF model + dataset downloads (the big one)
export LOGDIR="$ARTIFACT_DIR/checkpoints"  # checkpoints (run_self_distill.sh -> --output_dir)
export WANDB_DIR="$ARTIFACT_DIR/wandb"     # wandb local run files

# Group all runs under a dedicated wandb project (instead of the default "huggingface")
export WANDB_PROJECT=dSDPO-self-distill

# Launch self-distillation training (2 GPUs via accelerate_2gpu.yaml)
bash run_self_distill.sh
