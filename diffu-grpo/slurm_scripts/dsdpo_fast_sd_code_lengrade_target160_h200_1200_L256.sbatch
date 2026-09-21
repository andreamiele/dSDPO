#!/bin/bash
# Code self-distill, L=256 canvas, fast_dllm remasking, length-graded SD weight
# (sd_length_target=160) -- the standard K=1 recipe (dsdpo_fast_sd_code_lengrade_target160_L256.sbatch),
# repeated on 2x H200 and capped at max_steps=1200, for a FAIR wall-clock comparison against the
# K=6 ablation (mc16_22762586), which ran on H200 -- the original K=1 checkpoints (19562328/
# 21047839) ran on A100-80G, so any K=1-vs-K=6 wall-clock comparison using them is confounded by
# GPU generation, not just K. See the yaml
# (self_distill_fastdllm_L256_code_lengrade_target160_h200_1200.yaml) for the full writeup.
#SBATCH --job-name=sd_code_L256_lengrade_t160_h200_1200
#SBATCH --partition=h200
#SBATCH --time=10:00:00
#SBATCH --qos=h200-1day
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

export DATASET=code
export CONFIG=slurm_scripts/self_distill_fastdllm_L256_code_lengrade_target160_h200_1200.yaml
export RUN_PREFIX=sd_code_fastdllm_L256_lengrade_target160_h200_1200

bash run_self_distill.sh
