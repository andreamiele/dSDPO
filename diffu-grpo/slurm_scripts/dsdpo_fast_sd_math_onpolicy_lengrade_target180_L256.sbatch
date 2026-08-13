#!/bin/bash
# MATH self-distill, L=256 canvas, fast_dllm remasking, ON-POLICY + LENGTH-GRADED
# (sd_length_penalty=1.0, sd_length_target=180): identical to dsdpo_fast_sd_math_onpolicy_L256.sbatch
# (num_iterations=1 + sd_mc_samples=4, no off-policy reuse) except the length-graded reward is
# now active. target=180 is motivated by dParallel's own measured effective completion length at
# L=256 on MATH-500 (~150-172 tokens, see plots_fastdllm_math.ipynb) -- this run tests whether
# explicitly grading down over-long correct rollouts (this project's own base/on-policy
# completions average ~236-239 tokens at this canvas) can close some of the NFE gap to dParallel.
# See the yaml (self_distill_fastdllm_L256_math_onpolicy_lengrade_target180.yaml) for the full
# motivation and the length-penalty formula.
#
# OOM risk: same combo (num_iterations=1 + sd_mc_samples=4) that needed the h200 partition for
# the plain on-policy run (dsdpo_fast_sd_math_onpolicy_L256.sbatch) -- length-grading only
# reweights the SD loss, no extra activation memory, so h200 should be at least as sufficient
# here. Kept on h200 anyway rather than risking an a100-80g OOM partway through the sweep.
#SBATCH --job-name=sd_math_L256_onpolicy_lengrade_t180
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
export CONFIG=slurm_scripts/self_distill_fastdllm_L256_math_onpolicy_lengrade_target180.yaml
export RUN_PREFIX=sd_math_fastdllm_L256_onpolicy_lengrade_target180

# REQUIRED, do not drop: run_self_distill.sh unconditionally passes `--num_iterations $NUM_ITER`
# on the accelerate launch command line, and that cmdline flag OVERRIDES the yaml's
# num_iterations: 1 (NUM_ITER defaults to 4 if unset). Without this export, the job silently
# trains OFF-policy (num_iterations=4) despite the yaml and job name saying otherwise -- confirmed
# this exact bug once already in dsdpo_fast_sd_code_onpolicy_L256.sbatch (missing this export).
export NUM_ITER=1

bash run_self_distill.sh
