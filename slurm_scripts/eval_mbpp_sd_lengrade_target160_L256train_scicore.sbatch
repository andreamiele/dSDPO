#!/bin/bash
# Runs eval/run_mbpp_sd_lengrade_target160_ckpt_L256train_eval.sh on scicore: MBPP (sanitized
# test split) pass@1 fast_dllm threshold sweep (checkpoints 500/1000/1500 ONLY x canvases
# 128/256/512 x thresholds 0.5-0.99) for the length-graded code checkpoint at
# /scicore/home/rothvo/xu0005/dSDPO/checkpoints/sd_code_fastdllm_L256_lengrade_target160_21047839
# -- the retrain of run 19562328 with the checkpoint-retention fix (see the driver script's header
# for why). ck2000+ are deliberately NOT included here -- 19562328 already has real eval data for
# those under its own directory name, and since RUN_NAME here resolves to 21047839, the
# idempotency check can't see that existing data to skip against -- including them would
# redundantly re-run the full sweep instead. Same checkpoints already targeted for HumanEval by
# eval_humaneval_sd_lengrade_target160_L256train_scicore.sbatch, now scored against MBPP as a
# second held-out benchmark (never trained on, same as HumanEval).
#
# Idempotent: the script skips any thr dir that already has NUM_GPUS *_generations.json files, so
# if this hits the walltime before finishing all combos, just resubmit -- it picks up where it
# left off (same pattern as the naive run's eval_mbpp_sd_L256train_scicore.sbatch).
#SBATCH --job-name=eval_mbpp_sd_lengrade_t160_L256train
#SBATCH --partition=a100
#SBATCH --exclude=sgc02  # excluded across other eval jobs on this node after CUDA init failures
                         # (nvidia-smi showed both GPUs idle yet torch.Tensor.to() still failed
                         # with "device(s) busy or unavailable") -- see
                         # eval_humaneval_sd_L256train_scicore.sbatch. Remove once the node is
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
# NOTE: no HF_HUB_OFFLINE here. The base MODEL (GSAI-ML/LLaDA-8B-Instruct) and the mbpp
# ("sanitized") DATASET are both already cached under this HF_HOME from the naive run's MBPP eval
# -- see eval_mbpp_sd_L256train_scicore.sbatch's note if that's no longer true (e.g. a fresh
# HF_HOME). Left unset rather than assumed-safe HF_HUB_OFFLINE=1 for consistency with that run.

# faulthandler: cheap insurance against a repeat of the raw-SIGSEGV crash seen on the countdown
# eval sbatch (no Python traceback otherwise) -- see eval_mbpp_sd_L256train_scicore.sbatch.
export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_mbpp_sd_lengrade_target160_ckpt_L256train_eval.sh "${GPU_LIST:-0,1}"
