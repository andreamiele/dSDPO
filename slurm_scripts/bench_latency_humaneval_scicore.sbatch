#!/bin/bash
# Wall-clock latency/throughput: base vs dParallel vs TSD (LoRA merged), humaneval, 1x A100, bs1 x 4 thr + bs8 x 2 thr.
# TSD only, LoRA unmerged: MODELS=tsd EXTRA_ARGS=--no_merge sbatch slurm_scripts/bench_latency_humaneval_scicore.sbatch
# Restartable: settings with an existing *_generations.json are skipped.
#SBATCH --job-name=bench_latency_humaneval
#SBATCH --partition=a100
#SBATCH --exclude=sgc02
#SBATCH --time=16:00:00
#SBATCH --qos=a100-1day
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
export TIKTOKEN_CACHE_DIR="$ARTIFACT_DIR/tiktoken_cache"  # compute nodes are offline; scoring needs cl100k
export PYTHONFAULTHANDLER=1

CKPT=$ARTIFACT_DIR/checkpoints/sd_code_fastdllm_L256_lengrade_target160_19562328/checkpoint-2000
[ -d "$CKPT" ] || { echo "missing $CKPT"; exit 1; }

echo "SLURM_JOB_ID=$SLURM_JOB_ID  NODE=$SLURM_JOB_NODELIST"
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total,utilization.gpu --format=csv

python bench_latency.py --task humaneval --n -1 --seed 0 \
  --models ${MODELS:-base dparallel tsd} --tsd_checkpoint "$CKPT" ${EXTRA_ARGS:-} \
  --thr_bs1 0.8 0.9 0.95 0.99 --thr_bs8 0.9 0.99 \
  --out_dir latency_results/humaneval_L256_a100
