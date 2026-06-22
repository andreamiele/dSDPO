#!/bin/bash
#SBATCH --job-name=sdpo_traj_L256
#SBATCH --partition=a100
#SBATCH --time=01:00:00
#SBATCH --qos=a100-1day
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=shijian.xu@unibas.ch


# dLLM-trajectory SDPO, L=256 variant of run 186705 (only completion length + the L=256-necessary
# knobs differ; see sdpo_traj_fastdllm_L256.yaml header). Tests whether 186705's short effective
# length was an L=128 training artifact.
#
# NOTE: runs from the sdpo-trajectory WORKTREE so it picks up sdpo_traj_train.py / sdpo_traj_trainer.py
# (not on the main checkout). The worktree must remain on disk for the job to start.
cd ~/dSDPO/.claude/worktrees/sdpo-trajectory/diffu-grpo

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

# --- Route large artifacts to node-local NVMe on ivi-cn033 ---
ARTIFACT_DIR=/scicore/home/rothvo/xu0005/dSDPO
mkdir -p "$ARTIFACT_DIR"/hf_cache "$ARTIFACT_DIR"/checkpoints "$ARTIFACT_DIR"/wandb

export HF_HOME="$ARTIFACT_DIR/hf_cache"
export LOGDIR="$ARTIFACT_DIR/checkpoints"
export WANDB_DIR="$ARTIFACT_DIR/wandb"
export WANDB_PROJECT=dSDPO-sdpo-trajectory

export CONFIG=slurm_scripts/sdpo_traj_fastdllm_L256.yaml
export RUN_PREFIX=sdpo_traj_gsm8k_fastdllm_L256_2gpu

bash run_sdpo_traj.sh
