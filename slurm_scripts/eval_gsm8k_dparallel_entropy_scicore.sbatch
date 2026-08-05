#!/bin/bash
# Runs eval/run_gsm8k_dparallel_entropy_eval.sh on scicore: dParallel (Zigeng/dParallel-LLaDA-8B-
# instruct) GSM8K native entropy-threshold sweep, cross-canvas (128/256/512 x taus
# 0.3/0.5/0.7/1.0 = 12 combos). Companion to eval_gsm8k_dparallel_confidence_scicore.sbatch.
#
# Idempotent: the underlying script skips any tau dir that already has NUM_GPUS
# *_generations.json files, so if this hits the walltime before finishing all combos, just
# resubmit -- it picks up where it left off.
#SBATCH --job-name=eval_gsm8k_dparallel_entropy
#SBATCH --partition=a100
#SBATCH --exclude=sgc02  # see eval_gsm8k_dparallel_confidence_scicore.sbatch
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
# NOTE: no HF_HUB_OFFLINE -- see eval_gsm8k_dparallel_confidence_scicore.sbatch's note (dParallel
# model may not be cached on scicore yet).

export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_gsm8k_dparallel_entropy_eval.sh "${GPU_LIST:-0,1}"
