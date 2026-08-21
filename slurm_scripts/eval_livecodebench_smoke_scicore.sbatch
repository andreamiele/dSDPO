#!/bin/bash
# Smoke test of the brand-new LiveCodeBench harness on scicore: single config (gen_length=256,
# fast_dllm threshold=0.9) against raw GSAI-ML/LLaDA-8B-Instruct, no self-distill adapter.
# ~150-problem subset (dataset/livecodebench_release_v5_subset.jsonl, built once from the login
# node by eval/cache_livecodebench_subset.py -- compute nodes have no internet).
#
# Partition pinned to A100 only (40GB `a100` or 80GB `a100-80g`), NOT a100-fast/rtx4090/titan.
#SBATCH --job-name=eval_livecodebench_smoke
#SBATCH --partition=a100,a100-80g
#SBATCH --time=06:00:00
#SBATCH --qos=a100-6hours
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
# (dataset/livecodebench_release_v5_subset.jsonl), not from the Hub, so it needs no network at
# all at eval time.
export HF_HUB_OFFLINE=1
# tiktoken (used by parser_json.py/parse_and_get_acc.py for effective-token counts)
# lazily downloads its cl100k_base vocab from openaipublic.blob.core.windows.net on
# first use -- also blocked on this offline compute node. Pre-cached from the login
# node into TIKTOKEN_CACHE_DIR once; point every job at it.
export TIKTOKEN_CACHE_DIR="$ARTIFACT_DIR/tiktoken_cache"
export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_livecodebench_smoke_eval.sh "${GPU_LIST:-0,1}"
