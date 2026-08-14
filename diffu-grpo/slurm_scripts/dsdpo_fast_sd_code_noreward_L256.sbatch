#!/bin/bash
# Code self-distill, L=256 canvas, fast_dllm remasking, NO-REWARD ABLATION: sd_reward_weighting
# set to false in the yaml, so the SD loss drops the reward-weighted multiplication entirely --
# every valid position of every rollout is weighted 1.0 (pure trajectory-internal divergence, no
# reward signal). Single-variable A/B against dsdpo_fast_sd_code_L256.sbatch (identical otherwise:
# same dataset, same beta=0.0/sd_teacher_reg=none naive-SD setup, same num_iterations=4). Trains on
# KodCode-Light-RL-10K (data_utils.get_code_questions, same dataset already wired for the GRPO
# code_base.sbatch baseline); HumanEval is NOT trained on -- it has no train split (164 held-out
# problems) and stays a pure eval benchmark, scored with eval/human_eval.py.
#SBATCH --job-name=sd_code_L256_noreward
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

export DATASET=code
export CONFIG=slurm_scripts/self_distill_fastdllm_L256_code_noreward.yaml
export RUN_PREFIX=sd_code_fastdllm_L256_noreward

bash run_self_distill.sh
