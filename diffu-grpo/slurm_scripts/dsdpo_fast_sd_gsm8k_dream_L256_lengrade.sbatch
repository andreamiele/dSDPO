#!/bin/bash
# Dream-7B-Instruct GSM8K self-distill, L=256, length grading on (penalty 1.0, target 160).
# Same recipe as the LLaDA GSM8K main run apart from the model; config: self_distill_fastdllm_dream_L256_gsm8k_lengrade.yaml.
#SBATCH --job-name=sd_gsm8k_dream_L256_lengrade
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
export CONFIG=slurm_scripts/self_distill_fastdllm_dream_L256_gsm8k_lengrade.yaml
export RUN_PREFIX=sd_gsm8k_fastdllm_dream_L256_lengrade

bash run_self_distill.sh
