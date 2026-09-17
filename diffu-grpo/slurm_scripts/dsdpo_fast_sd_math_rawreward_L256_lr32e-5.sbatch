#!/bin/bash
# MATH self-distill, L=256 canvas, RAW-REWARD + reward weighting (sd_raw_rewards=true, default
# sd_reward_weighting), JSD teacher divergence, no trust-region -- identical recipe to the
# canvas-matched MATH baseline (self_distill_fastdllm_L256_math.yaml, run 187566) with ONE change:
# learning_rate 3e-6 -> 32e-5 (LoRA LR, since use_peft=true means only the LoRA adapter trains).
#SBATCH --job-name=sd_math_L256_lr32e-5
#SBATCH --partition=a100-80g
#SBATCH --time=23:00:00
#SBATCH --qos=a100-1day
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=shijian.xu@unibas.ch

module load CUDA/13.3
nvcc --version

cd ~/dSDPO/diffu-grpo

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

ARTIFACT_DIR=/scicore/home/rothvo/xu0005/dSDPO
mkdir -p "$ARTIFACT_DIR"/hf_cache "$ARTIFACT_DIR"/checkpoints "$ARTIFACT_DIR"/wandb

export HF_HOME="$ARTIFACT_DIR/hf_cache"
export LOGDIR="$ARTIFACT_DIR/checkpoints"
export WANDB_DIR="$ARTIFACT_DIR/wandb"
export WANDB_PROJECT=huggingface   # same wandb project as the other runs, so they group together

export DATASET=math
export CONFIG=slurm_scripts/self_distill_fastdllm_L256_math_lr32e-5.yaml
export RUN_PREFIX=sd_math_fastdllm_L256_lr32e-5

bash run_self_distill.sh
