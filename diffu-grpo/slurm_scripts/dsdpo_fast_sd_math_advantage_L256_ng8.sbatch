#!/bin/bash
# MATH self-distill, L=256 canvas, advantage-weighted (sd_raw_rewards=false), num_generations=8
# (doubled from the ng=4 baseline). Tests whether the L=256 advantage ceiling regression
# (35.0-35.7% across ck500/1000/1500, stable, below base@L256's 37.4%) is caused by
# num_generations=4 groups being too small to give group-relative advantage a non-degenerate
# signal on hard (low success-rate) MATH problems -- see the yaml
# (self_distill_fastdllm_L256_math_advantage_ng8.yaml) for the full writeup.
#SBATCH --job-name=sd_math_L256_advantage_ng8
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
export CONFIG=slurm_scripts/self_distill_fastdllm_L256_math_advantage_ng8.yaml
export RUN_PREFIX=sd_math_fastdllm_L256_advantage_ng8

bash run_self_distill.sh
