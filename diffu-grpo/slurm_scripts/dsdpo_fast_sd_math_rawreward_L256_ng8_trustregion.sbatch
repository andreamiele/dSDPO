#!/bin/bash
# MATH self-distill, L=256 canvas, RAW-REWARD, num_generations=8, sd_teacher_reg=trust-region.
# Single-variable A/B against sd_math_fastdllm_L256_rawreward_ng8_17596996 (roster #4): tests
# whether anchoring the SD teacher to the frozen init model (instead of the raw self-teacher)
# slows/prevents the progressive NFE-compression-without-accuracy pattern seen in every raw-reward
# run so far (187566, canvas-only, rawreward_ng8 -- see memory headline points 7/8). See the yaml
# (self_distill_fastdllm_L256_math_rawreward_ng8_trustregion.yaml) for the full motivation and the
# caveat about trust-region's one prior (failed, but for an unrelated reason) GSM8K run.
#
# Trust-region adds one extra forward per diffusion step during generation (LoRA adapter disabled)
# -> rollouts run ~2x slower than #4. The first submission (job 17766029) only had a 23h/1day
# budget and didn't finish -- bumped to 3 days here (2026-07-21). If still not enough, resubmit
# with resume_from_checkpoint: true in the yaml to continue from the last checkpoint.
#SBATCH --job-name=sd_math_L256_rawreward_ng8_trustregion
#SBATCH --partition=a100-80g
#SBATCH --time=3-00:00:00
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

export DATASET=math
export CONFIG=slurm_scripts/self_distill_fastdllm_L256_math_rawreward_ng8_trustregion.yaml
export RUN_PREFIX=sd_math_fastdllm_L256_rawreward_ng8_trustregion

bash run_self_distill.sh
