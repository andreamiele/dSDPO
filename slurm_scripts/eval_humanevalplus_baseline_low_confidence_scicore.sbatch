#!/bin/bash
# Runs eval/run_humanevalplus_baseline_low_confidence_eval.sh on scicore: low_confidence (fixed-step,
# no early exit) HumanEval+ sweep for the raw GSAI-ML/LLaDA-8B-Instruct model at gen_length
# 128/256/512 (T=64/128/256 respectively) -- the exact HumanEval-Plus counterpart of
# eval_humaneval_baseline_low_confidence_scicore.sbatch.
#
# Idempotent: the underlying script skips any T dir that already has NUM_GPUS
# *_generations.json files, so if this hits the walltime before finishing all 3 canvases, just
# resubmit -- it picks up where it left off.
#SBATCH --job-name=eval_code_plus_baseline_low_confidence
#SBATCH --partition=a100
#SBATCH --exclude=sgc02  # excluded across other eval jobs on this node after CUDA init failures
                         # -- see eval_humaneval_sd_L256train_scicore.sbatch. Remove once the node is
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
# NOTE: no HF_HUB_OFFLINE -- eval.py has to fetch the evalplus/humanevalplus DATASET from the
# Hub, which (unlike openai/openai_humaneval) has never been cached on scicore before. Per the
# same lesson learned in eval_humaneval_baseline_scicore.sbatch, HF_HUB_OFFLINE=1 fails with
# "ConnectionError: ... OfflineModeIsEnabled" on any not-yet-cached dataset load. Let this job
# fetch it once; it'll be cached under $HF_HOME after.

export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_humanevalplus_baseline_low_confidence_eval.sh "${GPU_LIST:-0,1}"
