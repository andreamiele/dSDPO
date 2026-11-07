#!/bin/bash
# RFT baseline for the LLaDA math main run: same recipe, standard MDM loss instead of TSD.
#SBATCH --job-name=rft_mdm_math_L256_onpolicy_lengrade_t180
#SBATCH --partition=h200
#SBATCH --time=4-00:00:00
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

# One of the OOM fallbacks for sd_mc_samples=4's ~4x SD-forward activation memory (K forward
# graphs held until backward) -- set proactively, no downside if unneeded.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export DATASET=math
export TRAIN_SCRIPT=rft_mdm_train.py
export CONFIG=slurm_scripts/rft_mdm_fastdllm_L256_math_onpolicy_lengrade_target180.yaml
export RUN_PREFIX=rft_mdm_math_fastdllm_L256_onpolicy_lengrade_target180

# REQUIRED, do not drop: run_self_distill.sh unconditionally passes `--num_iterations $NUM_ITER`
# on the accelerate launch command line, and that cmdline flag OVERRIDES the yaml's
# num_iterations: 1 (NUM_ITER defaults to 4 if unset). Without this export, the job silently
# trains OFF-policy (num_iterations=4) despite the yaml and job name saying otherwise -- confirmed
# this exact bug once already in dsdpo_fast_sd_code_onpolicy_L256.sbatch (missing this export).
export NUM_ITER=1

bash run_self_distill.sh
