#!/bin/bash
#SBATCH --job-name=sd_fastdllm_L256_math
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --gres=gpu:2
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --time=7-00:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# 186720's L=256 SD recipe (fast_dllm thr0.9, JSD, no-TR, sd_raw_rewards) trained on MATH instead
# of GSM8K. The data_utils.get_math_questions loader now pulls the FULL Hendrycks MATH train
# (~7.5K problems, disjoint from the MATH-500 eval). Tests whether SD avoids the L=256 length
# collapse when the canvas (256) matches the task's answer length (~236 for MATH).
cd ~/dSDPO/diffu-grpo

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

ARTIFACT_DIR=/nvmestore/mjazbec/dSDPO
mkdir -p "$ARTIFACT_DIR"/hf_cache "$ARTIFACT_DIR"/checkpoints "$ARTIFACT_DIR"/wandb
export HF_HOME="$ARTIFACT_DIR/hf_cache"
export LOGDIR="$ARTIFACT_DIR/checkpoints"
export WANDB_DIR="$ARTIFACT_DIR/wandb"
export WANDB_PROJECT=dSDPO-self-distill

export CONFIG=slurm_scripts/self_distill_fastdllm_L256_math.yaml
export RUN_PREFIX=sd_math_fastdllm_L256
export DATASET=math        # <-- REQUIRED: run_self_distill.sh passes --dataset $DATASET, which
                           # overrides the yaml's dataset field. Without this it trains GSM8K.

bash run_self_distill.sh
