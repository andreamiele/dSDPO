#!/bin/bash
# Runs eval/run_livecodebench_dparallel_confidence_eval.sh on scicore: dParallel (Zigeng/
# dParallel-LLaDA-8B-instruct) LiveCodeBench fast_dllm confidence-threshold sweep, cross-canvas
# (128/256/512 x thresholds 0.5-0.99 = 21 combos). No prior dParallel LiveCodeBench sweep exists
# in this repo -- companion to eval_mbpp_dparallel_confidence_scicore.sbatch /
# eval_humaneval_dparallel_confidence_scicore.sbatch, now filling the same gap for the third
# held-out code benchmark.
#
# NOTE: this evaluates against whatever dataset/livecodebench_release_v5_subset.jsonl currently
# contains (516 problems as of this writing) -- NOT directly comparable to the existing
# baseline/naive-checkpoint LiveCodeBench results, which were all computed on the earlier
# 150-problem version of that file. See the eval script's header for the full explanation.
#
# Idempotent: the underlying script skips any thr dir that already has NUM_GPUS
# *_generations.json files, so if this hits the walltime before finishing all combos, just
# resubmit -- it picks up where it left off.
#SBATCH --job-name=eval_lcb_dparallel_confidence
#SBATCH --partition=a100
#SBATCH --exclude=sgc02  # excluded across other eval jobs on this node after CUDA init failures
                         # (nvidia-smi showed both GPUs idle yet torch.Tensor.to() still failed
                         # with "device(s) busy or unavailable") -- see
                         # eval_gsm8k_dparallel_confidence_scicore.sbatch. Remove once the node
                         # is confirmed fixed.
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

cd ~/dSDPO-lcb/eval

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

ARTIFACT_DIR=/scicore/home/rothvo/xu0005/dSDPO
export HF_HOME="$ARTIFACT_DIR/hf_cache"
# NOTE: no HF_HUB_OFFLINE -- same reasoning as eval_mbpp_dparallel_confidence_scicore.sbatch /
# eval_gsm8k_dparallel_confidence_scicore.sbatch: the dParallel checkpoint may not be cached
# under this HF_HOME yet. Let this job fetch it once; it'll be cached for subsequent runs.

export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_livecodebench_dparallel_confidence_eval.sh "${GPU_LIST:-0,1}"
