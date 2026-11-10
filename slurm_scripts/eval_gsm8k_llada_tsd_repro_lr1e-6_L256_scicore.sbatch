#!/bin/bash
# Runs eval/run_gsm8k_llada_ckpt_eval.sh on scicore for sd_gsm8k_fastdllm_L256_lengrade_repro_lr1e-6_30842275 (ckpts 1000/2000/3000).
# Resubmit if it hits the walltime; finished thresholds are skipped.
#SBATCH --job-name=eval_gsm8k_llada_tsd_repro_lr1e-6_L256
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
export TIKTOKEN_CACHE_DIR="$ARTIFACT_DIR/tiktoken_cache"
export PYTHONFAULTHANDLER=1
export RUNDIR=/scicore/home/rothvo/xu0005/dSDPO/checkpoints/sd_gsm8k_fastdllm_L256_lengrade_repro_lr1e-6_30842275

echo "SLURM_JOB_ID=$SLURM_JOB_ID  NODE=$SLURM_JOB_NODELIST  RUNDIR=$RUNDIR"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

bash run_gsm8k_llada_ckpt_eval.sh "${GPU_LIST:-0,1}"
