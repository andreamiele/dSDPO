#!/bin/bash
# MATH self-distill, L=512 canvas, length-graded SD weight (same fix as the GSM8K L=256
# regression in l256-nfe-fix, RESULTS.md, applied here to give MATH room past its L=256 natural
# length). sd_length_target in the yaml is a PLACEHOLDER pending eval/run_math_L512_probe.sh --
# run that first and update the yaml before submitting this job.
#SBATCH --job-name=sd_math_L512_lengrade
#SBATCH --partition=h200
#SBATCH --time=3-00:00:00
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
export WANDB_PROJECT=dsdpo-fast-sd

export DATASET=math
export CONFIG=slurm_scripts/self_distill_fastdllm_L512_math_lengrade.yaml
export RUN_PREFIX=dsdpo_fast_sd_math_L512_lengrade

bash run_self_distill.sh