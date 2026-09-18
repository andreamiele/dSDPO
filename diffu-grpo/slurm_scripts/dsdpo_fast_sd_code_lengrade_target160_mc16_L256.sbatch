#!/bin/bash
# Code self-distill, L=256 canvas, fast_dllm remasking, length-graded SD weight
# (sd_length_target=160) -- large-K Monte-Carlo SD objective ablation (sd_mc_samples=16) against
# dsdpo_fast_sd_code_lengrade_target160_L256.sbatch's default K=1. Downgraded from the exact
# full-sum objective (sd_use_mc=false, sum over every t) after that OOM'd even on 2x H200 at
# per_device_train_batch_size=2 -- T (data-dependent) was too large/unbounded, and a code-level
# O(1)-memory fix was rejected as unsafe under this repo's DeepSpeed ZeRO-2 setup. K=16 is a
# known-bounded ~16x memory cost instead, and sd_mc_samples is now the ONLY variable changed vs
# the baseline (batch size reverted to match it exactly). See the yaml
# (self_distill_fastdllm_L256_code_lengrade_target160_mc16.yaml) for the full writeup.
#SBATCH --job-name=sd_code_L256_lengrade_t160_mc16
#SBATCH --partition=h200
#SBATCH --time=2-00:00:00
#SBATCH --qos=h200-1week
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

# K=16 and K=8 both OOM'd on 2x H200 (K=8 was right at the edge: "tried to allocate 42 MiB, 22
# MiB free"). Per the error message's own suggestion, in case any of the shortfall is fragmentation.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export DATASET=code
export CONFIG=slurm_scripts/self_distill_fastdllm_L256_code_lengrade_target160_mc16.yaml
export RUN_PREFIX=sd_code_fastdllm_L256_lengrade_target160_mc16

bash run_self_distill.sh
