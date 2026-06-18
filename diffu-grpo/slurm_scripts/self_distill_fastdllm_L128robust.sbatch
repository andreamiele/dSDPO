#!/bin/bash
#SBATCH --job-name=sd_fastdllm_L128robust
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --gres=gpu:2
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --time=7-00:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# L=128 + ROBUST reward run. Identical to 186544 (L=128, fast_dllm thr0.9, JSD, no trust-region,
# sd_per_rollout_t=false) EXCEPT sd_robust_correctness: true -> isolates the eval-matched numeric
# correctness reward at L=128 (the L=256 run 186720 changed both length and reward simultaneously,
# so this disentangles which knob mattered). Mean NFE is now logged to wandb (trainer change).
cd ~/dSDPO/diffu-grpo

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

ARTIFACT_DIR=/nvmestore/mjazbec/dSDPO
mkdir -p "$ARTIFACT_DIR"/hf_cache "$ARTIFACT_DIR"/checkpoints "$ARTIFACT_DIR"/wandb
export HF_HOME="$ARTIFACT_DIR/hf_cache"
export LOGDIR="$ARTIFACT_DIR/checkpoints"
export WANDB_DIR="$ARTIFACT_DIR/wandb"
export WANDB_PROJECT=dSDPO-self-distill

export CONFIG=slurm_scripts/self_distill_fastdllm_L128robust.yaml
export RUN_PREFIX=sd_gsm8k_fastdllm_L128robust
# Robust (eval-matched) numeric correctness reward is set via sd_robust_correctness: true in the
# yaml (self_distill_train.py translates it to the SD_ROBUST_CORRECTNESS env var at startup).

bash run_self_distill.sh
