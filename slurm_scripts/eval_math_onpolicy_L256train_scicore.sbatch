#!/bin/bash
# Runs eval/run_math_onpolicy_L256train_eval.sh on scicore: MATH-500 fast_dllm threshold sweep
# (checkpoints per that script's CHECKPOINTS array x thresholds 0.6-0.99 -- edit both in sync if
# more checkpoints land later), native gen_length=256
# (matches the training canvas AND the 187566/naive comparison canvas), for the L=256 ON-POLICY
# self-distill run (diffu-grpo/slurm_scripts/self_distill_fastdllm_L256_math_onpolicy.yaml /
# dsdpo_fast_sd_math_onpolicy_L256.sbatch, job 20276816,
# run_name=sd_math_fastdllm_L256_onpolicy_20276816).
#
# RUN_NAME defaults to the actual training job above; override via --export if evaluating a
# different run, e.g.:
#   sbatch --export=RUN_NAME=sd_math_fastdllm_L256_onpolicy_<jobid> eval_math_onpolicy_L256train_scicore.sbatch
#
# Idempotent: the script skips any thr dir that already has NUM_GPUS *_generations.json files, so
# if this hits the walltime before finishing all combos, just resubmit -- it picks up where it
# left off (same pattern as eval_code_sd_L256train_scicore.sbatch).
#SBATCH --job-name=eval_math_onpolicy_L256train
#SBATCH --partition=a100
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

cd ~/dSDPO/eval

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

RUN_NAME=${RUN_NAME:?must pass RUN_NAME via --export, e.g. --export=RUN_NAME=sd_math_fastdllm_L256_onpolicy_<jobid>}

ARTIFACT_DIR=/scicore/home/rothvo/xu0005/dSDPO
export HF_HOME="$ARTIFACT_DIR/hf_cache"
# NOTE: no HF_HUB_OFFLINE here -- same reasoning as eval_code_sd_L256train_scicore.sbatch. The
# base model is cached (this checkpoint trained from it under the same HF_HOME), but eval.py may
# still need to fetch the math500/HuggingFaceH4 eval dataset from the Hub the first time this
# particular eval path runs on scicore; let it fetch once, it's cached under $HF_HOME after.

# Diagnostic: this job's own view of its GPU allocation, before doing anything else with it --
# same convention as eval_code_sd_L256train_scicore.sbatch (that file added this after a
# node-specific CUDA/driver fault that nvidia-smi alone didn't explain).
echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_math_onpolicy_L256train_eval.sh "$RUN_NAME" "${GPU_LIST:-0,1}"
