#!/bin/bash
# MATH self-distill, L=256 canvas (canvas-matched, same as 187566), sd_raw_rewards=false
# (advantage-weighted). Experiment #1 of the MATH-500 plan, currently top priority: 187566 (this
# same canvas, sd_raw_rewards=true) has an accuracy ceiling BELOW the untrained base model on
# MATH-500 -- suspected selection-bias from MATH's low base correctness rate (~35-37%) starving
# the correct-only raw-reward gate. This run tests whether advantage-weighting (all rollouts
# contribute, wrong ones get an anti-distillation gradient) recovers the ceiling. See the yaml
# (self_distill_fastdllm_L256_math_advantage.yaml) for the full writeup.
#SBATCH --job-name=sd_math_L256_advantage
#SBATCH --partition=a100-80g
#SBATCH --time=3-00:00:00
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
export WANDB_PROJECT=dsdpo-fast-sd

export DATASET=math
export CONFIG=slurm_scripts/self_distill_fastdllm_L256_math_advantage.yaml
export RUN_PREFIX=dsdpo_fast_sd_math_L256_advantage

bash run_self_distill.sh
