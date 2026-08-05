#!/bin/bash
# Code self-distill, L=256 canvas, fast_dllm remasking, ON-POLICY control: num_iterations=1 +
# sd_mc_samples=4 (fresh generation every step, no off-policy reuse; 4 MC t-draws/update instead
# of relying on num_iterations>1's reuse for per-trajectory t-coverage). No length grading, no
# other changes vs dsdpo_fast_sd_code_L256.sbatch (naive) -- isolates on-policy-vs-off-policy as
# the only variable. See the yaml (self_distill_fastdllm_L256_code_onpolicy.yaml) for the full
# motivation/writeup, including the num_train_epochs=4 step-budget-matching arithmetic.
#
# OOM risk: this exact combo (num_iterations=1 + sd_mc_samples=4) previously OOM'd on 48GB cards
# at the smaller L=128 canvas (HANDOFF.md §5, job 188339, unfinished/unresolved) --
# gradient_checkpointing is NOT available as a mitigation (LLaDAModelLM doesn't support it).
# We're on 80GB cards at L=256 here -- more headroom, but longer sequences than that failed
# attempt, so this is NOT a confirmed-safe config. PYTORCH_CUDA_ALLOC_CONF below is one of the
# HANDOFF-listed fallbacks, set proactively since it has no downside; if it still OOMs, drop
# sd_mc_samples to 2 or per_device_train_batch_size to 2 in the yaml. Recommend a short
# max_steps smoke test before trusting the multi-day walltime budget below.
#SBATCH --job-name=sd_code_L256_onpolicy
#SBATCH --partition=a100-80g
#SBATCH --time=4-00:00:00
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

# One of the HANDOFF-documented OOM fallbacks for sd_mc_samples=4's ~4x SD-forward activation
# memory (K forward graphs held until backward) -- set proactively, no downside if unneeded.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export DATASET=code
export CONFIG=slurm_scripts/self_distill_fastdllm_L256_code_onpolicy.yaml
export RUN_PREFIX=sd_code_fastdllm_L256_onpolicy

bash run_self_distill.sh
