#!/bin/bash
# One-time job: merge GSAI-ML/ESPO-Countdown (a LoRA adapter on top of GSAI-ML/LLaDA-8B-Instruct,
# NOT a full fine-tuned checkpoint like diffusion-reasoning/gdsd_countdown_llada) into its base
# model, and save the result as a single full-FT checkpoint directory.
#
# Run this ONCE before submitting dsdpo_fast_sd_countdown_espo_L128.sbatch /
# dsdpo_fast_sd_countdown_espo_L256.sbatch, which both point model_path at the merged output below.
# Both self_distill_fastdllm_countdown_espo_L{128,256}.yaml configs read model_path from a merged
# checkpoint (not straight from GSAI-ML/ESPO-Countdown) because self_distill_train.py always builds
# a fresh LoraConfig on top of `model_path` -- it has no way to load an existing adapter and keep
# training it -- so ESPO's adapter has to be flattened into the base weights first.
#SBATCH --job-name=merge_espo_countdown
#SBATCH --partition=a100-80g
#SBATCH --time=01:00:00
#SBATCH --qos=a100-6hours
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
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
mkdir -p "$ARTIFACT_DIR"/hf_cache

export HF_HOME="$ARTIFACT_DIR/hf_cache"

MERGED_MODEL_DIR="$ARTIFACT_DIR/merged_checkpoints/espo_countdown_llada"

python merge_lora_checkpoint.py \
    --base_model_path GSAI-ML/LLaDA-8B-Instruct \
    --lora_path GSAI-ML/ESPO-Countdown \
    --output_dir "$MERGED_MODEL_DIR"
