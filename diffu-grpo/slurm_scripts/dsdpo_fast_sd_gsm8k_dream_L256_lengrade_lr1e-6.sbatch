#!/bin/bash
# Dream-7B-Instruct GSM8K TSD, LLaDA repro recipe (lengrade, penalty 1.0, target 160, beta 0.04) at lr 1e-6.
# Config: self_distill_fastdllm_dream_L256_gsm8k_lengrade_lr1e-6.yaml.
#SBATCH --job-name=sd_gsm8k_dream_L256_lengrade_lr1e-6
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
export WANDB_PROJECT=huggingface

export MODEL_PATH=Dream-org/Dream-v0-Instruct-7B   # required: run_self_distill.sh defaults to LLaDA
export DATASET=gsm8k
export CONFIG=slurm_scripts/self_distill_fastdllm_dream_L256_gsm8k_lengrade_lr1e-6.yaml
export RUN_PREFIX=sd_gsm8k_fastdllm_dream_L256_lengrade_lr1e-6

bash run_self_distill.sh
