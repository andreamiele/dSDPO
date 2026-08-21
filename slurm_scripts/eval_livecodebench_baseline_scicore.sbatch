#!/bin/bash
# Full threshold sweep (0.5-0.99) for LiveCodeBench at gen_length=256, raw GSAI-ML/LLaDA-8B-Instruct,
# no self-distill adapter. Companion baseline to whatever L=256 code self-distill checkpoint gets
# trained from diffu-grpo/slurm_scripts/self_distill_fastdllm_L256_code.yaml.
#
# Partition pinned to A100 only (40GB `a100` or 80GB `a100-80g`), NOT a100-fast/rtx4090/titan.
# Idempotent: the underlying script skips any thr dir that already has NUM_GPUS
# *_generations.json files, so if this hits the walltime before finishing all 7 thresholds, just
# resubmit -- it picks up where it left off.
#SBATCH --job-name=eval_livecodebench_baseline
#SBATCH --partition=a100,a100-80g
#SBATCH --time=23:00:00
#SBATCH --qos=a100-1day
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

module load CUDA/13.3
module load Miniconda3/24.7.1-0
nvcc --version

cd ~/dSDPO-lcb/eval

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

ARTIFACT_DIR=/scicore/home/boguno0000/miele0000/dSDPO_artifacts
export HF_HOME="$ARTIFACT_DIR/hf_cache"
# Fully offline: a100/a100-80g compute nodes have no route to huggingface.co (confirmed via
# srun probe -- DNS resolves, TCP connect times out). GSAI-ML/LLaDA-8B-Instruct was pre-fetched
# from the login node. LiveCodeBench itself is read from the local JSONL cache
# (dataset/livecodebench_release_v5_subset.jsonl), so it needs no network at all at eval time.
export HF_HUB_OFFLINE=1
# tiktoken (used by parser_json.py for effective-token counts) lazily downloads its cl100k_base
# vocab on first use -- also blocked here. Pre-cached from the login node.
export TIKTOKEN_CACHE_DIR="$ARTIFACT_DIR/tiktoken_cache"
export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_livecodebench_baseline_eval.sh "${GPU_LIST:-0,1}"
