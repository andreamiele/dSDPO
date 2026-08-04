#!/bin/bash
# Code self-distill, L=256 canvas, fast_dllm remasking, length-graded SD weight
# (sd_length_target=160). Length-graded variant of dsdpo_fast_sd_code_L256.sbatch (naive, no
# length grading) -- same dataset (KodCode-Light-RL-10K via data_utils.get_code_questions), same
# canvas/prompt budget, same beta=0.0 (no KL-to-reference), ONLY sd_length_penalty/sd_length_target
# added, so ck<N> here is directly comparable to sd_code_fastdllm_L256_naive_18139361's ck<N> on
# MBPP/HumanEval. See the yaml
# (self_distill_fastdllm_L256_code_lengrade_target160.yaml) for the full motivation/writeup.
#SBATCH --job-name=sd_code_L256_lengrade_t160
#SBATCH --partition=a100-80g
#SBATCH --time=2-00:00:00
#SBATCH --qos=a100-1week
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
export CONFIG=slurm_scripts/self_distill_fastdllm_L256_code_lengrade_target160.yaml
export RUN_PREFIX=sd_code_fastdllm_L256_lengrade_target160

bash run_self_distill.sh
