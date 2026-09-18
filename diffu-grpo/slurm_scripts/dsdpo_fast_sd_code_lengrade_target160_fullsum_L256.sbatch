#!/bin/bash
# Code self-distill, L=256 canvas, fast_dllm remasking, length-graded SD weight
# (sd_length_target=160) -- FULL multi-timestep SD objective ablation (sd_use_mc: false) against
# dsdpo_fast_sd_code_lengrade_target160_L256.sbatch's 1-draw Monte-Carlo objective (sd_use_mc: true,
# sd_mc_samples=1, the config used everywhere else in this repo). Only sd_use_mc changes -- same
# dataset, canvas, length-grading, LR, reward weighting, JSD, everything -- so any accuracy/NFE
# delta on MBPP/HumanEval isolates the MC-vs-full-sum objective choice cleanly. See the yaml
# (self_distill_fastdllm_L256_code_lengrade_target160_fullsum.yaml) for the full writeup.
#
# COST WARNING: T-times more expensive per step than the MC baseline (T = denoising steps, data-
# dependent). Even 2x H200 OOM'd at the unchanged batch size, so the yaml now drops
# per_device_train_batch_size/num_generations 4 -> 2 (grad_accum 4 -> 8 to compensate) -- see the
# yaml for why (a code-level fix was rejected, DeepSpeed ZeRO-2 makes it unsafe). Next fallback if
# this still OOMs: 1 / grad_accum 16.
#SBATCH --job-name=sd_code_L256_lengrade_t160_fullsum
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

export DATASET=code
export CONFIG=slurm_scripts/self_distill_fastdllm_L256_code_lengrade_target160_fullsum.yaml
export RUN_PREFIX=sd_code_fastdllm_L256_lengrade_target160_fullsum

bash run_self_distill.sh
