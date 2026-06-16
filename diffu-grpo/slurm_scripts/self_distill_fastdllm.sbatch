#!/bin/bash
#SBATCH --job-name=self_distill_fastdllm
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --gres=gpu:2
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --time=7-00:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Self-distillation with fast_dllm (confidence-threshold) rollout decoding during training.
# Same objective as run 185966 (JSD, no trust-region); only the rollout decoder changes
# from low_confidence to fast_dllm (thr=0.8), so training-time states match the fast_dllm
# decoder we evaluate with.
cd ~/dSDPO/diffu-grpo

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

# --- Route large artifacts to node-local NVMe on ivi-cn033 ---
ARTIFACT_DIR=/nvmestore/mjazbec/dSDPO
mkdir -p "$ARTIFACT_DIR"/hf_cache "$ARTIFACT_DIR"/checkpoints "$ARTIFACT_DIR"/wandb

export HF_HOME="$ARTIFACT_DIR/hf_cache"
export LOGDIR="$ARTIFACT_DIR/checkpoints"
export WANDB_DIR="$ARTIFACT_DIR/wandb"
export WANDB_PROJECT=dSDPO-self-distill

# Select the fast_dllm training config + a distinct run-name prefix (run_self_distill.sh
# appends the SLURM job id). Defaults in run_self_distill.sh reproduce the low_confidence run.
export CONFIG=slurm_scripts/self_distill_fastdllm.yaml
export RUN_PREFIX=sd_gsm8k_fastdllm_2gpu

bash run_self_distill.sh
