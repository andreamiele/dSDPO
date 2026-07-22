#!/bin/bash
# MATH self-distill, L=256 canvas, RAW-REWARD, num_generations=4, policy-level KL-to-reference
# regularization (self.beta, now wired into _sd_loss_at_step -- see self_distill_trainer.py and the
# yaml for the full writeup). Single-variable A/B against 187566 (roster #1, plain rawreward ng4,
# same yaml minus this trainer.py change): tests whether regularizing the actual generation POLICY
# (not just the cached SD teacher target, which is what trust-region #17/#18 does) slows/prevents the
# progressive NFE-compression / checkpoint-degradation-with-training pattern seen in every raw-reward
# run so far. sd_teacher_reg stays "none" -- trust-region is NOT enabled, this isolates the KL-reg
# effect on its own.
#
# Cheap relative to trust-region: one extra no-grad forward per MC sample during backward (not per
# diffusion step during generation), so this should run at roughly #1's original speed -- no OOM risk
# expected on 2x80G, unlike ng8-trust-region.
#SBATCH --job-name=sd_math_L256_rawreward_ng4_klreg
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

export DATASET=math
export CONFIG=slurm_scripts/self_distill_fastdllm_L256_math_rawreward_ng4_klreg.yaml
export RUN_PREFIX=sd_math_fastdllm_L256_rawreward_ng4_klreg

bash run_self_distill.sh
