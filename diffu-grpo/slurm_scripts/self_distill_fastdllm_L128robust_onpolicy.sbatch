#!/bin/bash
#SBATCH --job-name=sd_L128robust_onpolicy
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --gres=gpu:2
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --time=7-00:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# ON-POLICY control vs 186911 (L=128 GSM8K robust). Same recipe EXCEPT num_iterations=1 +
# sd_mc_samples=4: a single on-policy gradient update per generation that averages 4 MC timestep
# draws, instead of reusing one generation across 4 off-policy inner updates. Tests whether the
# off-policy data-reuse in num_iterations>1 costs anything. Generation runs every step (no 4x
# amortization) so it's ~4x more rollouts/grad-step; epochs bumped to reach ck2000, cancel after.
cd ~/dSDPO/diffu-grpo

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

ARTIFACT_DIR=/nvmestore/mjazbec/dSDPO
mkdir -p "$ARTIFACT_DIR"/hf_cache "$ARTIFACT_DIR"/checkpoints "$ARTIFACT_DIR"/wandb
export HF_HOME="$ARTIFACT_DIR/hf_cache"
export LOGDIR="$ARTIFACT_DIR/checkpoints"
export WANDB_DIR="$ARTIFACT_DIR/wandb"
export WANDB_PROJECT=dSDPO-self-distill

export CONFIG=slurm_scripts/self_distill_fastdllm_L128robust_onpolicy.yaml
export RUN_PREFIX=sd_gsm8k_fastdllm_L128robust_onpolicy
export NUM_ITER=1   # <-- REQUIRED: run_self_distill.sh passes --num_iterations, which overrides the
                    # yaml's num_iterations: 1. Without this it runs num_iterations=4 (off-policy).
# DATASET defaults to gsm8k in run_self_distill.sh (the yaml's dataset: gsm8k also matches).

bash run_self_distill.sh
