#!/bin/bash
# Runs eval/run_humaneval_sd_lengrade_target160_mc16_ckpt_L256train_eval.sh on scicore: HumanEval
# pass@1 fast_dllm threshold sweep (all checkpoints on disk x canvases 128/256/512 x thresholds
# 0.5-0.99) for the mc16 (sd_mc_samples=6) code checkpoint at
# /scicore/home/rothvo/xu0005/dSDPO/checkpoints/sd_code_fastdllm_L256_lengrade_target160_mc16_22762586.
#
# Idempotent: the driver script skips any thr dir that already has NUM_GPUS *_generations.json
# files, so if this hits the walltime before finishing all combos, just resubmit -- it picks up
# where it left off (same pattern as the K=1 sibling's eval_humaneval_sd_lengrade_target160_L256train_scicore.sbatch).
#SBATCH --job-name=eval_humaneval_sd_lengrade_t160_mc16_L256train
#SBATCH --partition=a100
#SBATCH --exclude=sgc02  # excluded across other eval jobs on this node after CUDA init failures
                         # (nvidia-smi showed both GPUs idle yet torch.Tensor.to() still failed
                         # with "device(s) busy or unavailable"). Remove once the node is
                         # confirmed fixed.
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

ARTIFACT_DIR=/scicore/home/rothvo/xu0005/dSDPO
export HF_HOME="$ARTIFACT_DIR/hf_cache"
# NOTE: no HF_HUB_OFFLINE here. The base MODEL (GSAI-ML/LLaDA-8B-Instruct) and the
# openai/openai_humaneval DATASET are both already cached under this HF_HOME from earlier
# HumanEval evals.

# faulthandler: cheap insurance against a raw-SIGSEGV crash with no Python traceback (seen once
# already on job submitted 2026-09-19, exitcode -11 ~1 min after launch, before any generation
# output -- likely a flaky node, but this at least gets a traceback on the next occurrence).
export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_humaneval_sd_lengrade_target160_mc16_ckpt_L256train_eval.sh "${GPU_LIST:-0,1}"
