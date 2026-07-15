#!/bin/bash
# MATH self-distill, L=256 canvas, RAW-REWARD (sd_raw_rewards=true), num_generations=8. Raw-reward
# arm of the 2x2 (reward type x num_generations) grid -- tests whether 187566's accuracy-ceiling
# regression (32.4% < base@L256's 37.4%) was purely a statistical sparsity problem (fixable by
# more samples per prompt) or specifically required advantage's negative-gradient mechanism. See
# the yaml (self_distill_fastdllm_L256_math_rawreward_ng8.yaml) for the full writeup.
#SBATCH --job-name=sd_math_L256_rawreward_ng8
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
export CONFIG=slurm_scripts/self_distill_fastdllm_L256_math_rawreward_ng8.yaml
export RUN_PREFIX=sd_math_fastdllm_L256_rawreward_ng8

bash run_self_distill.sh
