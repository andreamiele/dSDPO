#!/bin/bash
# MATH self-distill, L=256 canvas, fast_dllm remasking, ON-POLICY control: num_iterations=1 +
# sd_mc_samples=4 (fresh generation every step, no off-policy reuse; 4 MC t-draws/update instead
# of relying on num_iterations>1's reuse for per-trajectory t-coverage). No length grading, no
# other changes vs self_distill_fastdllm_L256_math.sbatch (187566, naive) -- isolates
# on-policy-vs-off-policy as the only variable. See the yaml
# (self_distill_fastdllm_L256_math_onpolicy.yaml) for the full motivation, including why beta is
# explicitly 0.0 here (not 187566's 0.04) and the num_train_epochs=4 step-budget-matching logic.
#
# OOM risk: this exact combo (num_iterations=1 + sd_mc_samples=4) OOM'd on an 80GB A100 for the
# code on-policy config at max_completion_length=256/max_prompt_length=400 (656 total tokens/seq) --
# see dsdpo_fast_sd_code_onpolicy_L256.sbatch. This config's canvas is smaller (256+256=512 total),
# so it MAY fit on a100-80g, but is not guaranteed -- gradient_checkpointing is NOT a valid
# mitigation (LLaDAModelLM doesn't support it, see yaml comment). If this OOMs, switch --partition
# to h200 (141GB/GPU, --qos=h200-1week) the way the code run did, rather than lowering sd_mc_samples
# (which would weaken the on-policy ablation this config exists to run).
#SBATCH --job-name=sd_math_L256_onpolicy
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
export CONFIG=slurm_scripts/self_distill_fastdllm_L256_math_onpolicy.yaml
export RUN_PREFIX=sd_math_fastdllm_L256_onpolicy

# REQUIRED, do not drop: run_self_distill.sh unconditionally passes `--num_iterations $NUM_ITER`
# on the accelerate launch command line, and that cmdline flag OVERRIDES the yaml's
# num_iterations: 1 (NUM_ITER defaults to 4 if unset). Without this export, the job silently
# trains OFF-policy (num_iterations=4) despite the yaml and job name saying otherwise --
# confirmed this exact bug in dsdpo_fast_sd_code_onpolicy_L256.sbatch (missing this export;
# its checkpoints turned out to have num_iterations=4, max_steps=18000 instead of the intended
# 4500, i.e. never actually ran on-policy). Do NOT copy that script's env-var block without
# also adding this line.
export NUM_ITER=1

bash run_self_distill.sh
