#!/bin/bash
# Matched-context accuracy/calibration on masked GSM8K references: base vs TSD repro ck2000 (LoRA unmerged), 1x A100.
#SBATCH --job-name=calib_matched_gsm8k
#SBATCH --partition=a100
#SBATCH --exclude=sgc02
#SBATCH --time=06:00:00
#SBATCH --qos=a100-6hours
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=shijian.xu@unibas.ch

module load CUDA/13.3

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

ARTIFACT_DIR=/scicore/home/rothvo/xu0005/dSDPO
export HF_HOME="$ARTIFACT_DIR/hf_cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONFAULTHANDLER=1

CKPT=$ARTIFACT_DIR/checkpoints/sd_gsm8k_fastdllm_L256_lengrade_repro_30589572/checkpoint-2000
[ -d "$CKPT" ] || { echo "missing $CKPT"; exit 1; }

echo "SLURM_JOB_ID=$SLURM_JOB_ID  NODE=$SLURM_JOB_NODELIST"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

python calib_matched_context.py --checkpoint "$CKPT" --n ${N:--1} --batch_size 16 --seed 0 \
  --out_dir calib_results/gsm8k_L256_tsd_repro_ck2000
