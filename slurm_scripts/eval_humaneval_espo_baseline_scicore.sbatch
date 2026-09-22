#!/bin/bash
# Runs eval/run_humaneval_espo_baseline_eval.sh on scicore: fast_dllm threshold sweep
# (canvases 128/256/512 x thresholds 0.5-0.99 = 21 combos) for the raw merged ESPO-Code
# checkpoint on HumanEval, no self-distill adapter -- the "before SD training" comparison point
# for the ESPO-Code SD checkpoint sweeps (eval_humaneval_sd_espo_L256train_scicore.sbatch /
# eval_humaneval_sd_lengrade_target160_espo_L256train_scicore.sbatch), same role
# eval_countdown_espo_baseline_scicore.sbatch plays for Countdown.
#
# PRECONDITION: the merged ESPO-Code checkpoint must already exist at
# /scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_code_llada (prepared locally via
# diffu-grpo/prepare_full_checkpoint.py and copied to scicore).
#
# Idempotent: the underlying script skips any thr dir that already has NUM_GPUS
# *_generations.json files, so if this hits the walltime before finishing all combos, just
# resubmit -- it picks up where it left off.
#SBATCH --job-name=eval_humaneval_espo_baseline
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

ARTIFACT_DIR=/scicore/home/rothvo/xu0005/dSDPO
export HF_HOME="$ARTIFACT_DIR/hf_cache"
# NOTE: no HF_HUB_OFFLINE here -- the merged ESPO-Code checkpoint is a local path, not a HF repo,
# so nothing needs fetching for --model_path itself, but eval.py may still need to fetch the
# HumanEval dataset from the Hub the first time.

export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_humaneval_espo_baseline_eval.sh "${GPU_LIST:-0,1}"
