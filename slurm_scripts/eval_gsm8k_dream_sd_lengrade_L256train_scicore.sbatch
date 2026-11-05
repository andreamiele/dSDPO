#!/bin/bash
# Runs eval/run_gsm8k_dream_sd_lengrade_ckpt_eval.sh on scicore: fast_dllm threshold sweep (L=256) for the
# Dream-7B GSM8K self-distill run sd_gsm8k_fastdllm_dream_L256_lengrade_29591338, checkpoints 500/1000/3736.
# Resubmit if it hits the walltime; finished thresholds are skipped.
#SBATCH --job-name=eval_gsm8k_dream_sd_lengrade_L256train
#SBATCH --partition=a100
#SBATCH --exclude=sgc02  # CUDA init failures on this node, see eval_gsm8k_baseline_scicore.sbatch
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
# Compute nodes have no internet; fill once on the login node:
#   TIKTOKEN_CACHE_DIR=/scicore/home/rothvo/xu0005/dSDPO/tiktoken_cache python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"
export TIKTOKEN_CACHE_DIR="$ARTIFACT_DIR/tiktoken_cache"
export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_gsm8k_dream_sd_lengrade_ckpt_eval.sh "${GPU_LIST:-0,1}"
