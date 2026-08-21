#!/bin/bash
# Runs eval/run_livecodebench_sd_ck2000_crosscanvas_eval.sh: LiveCodeBench pass@1 fast_dllm
# threshold sweep (0.5-0.99) x canvases {128,256,512} for checkpoint-2000 of the L=256 code
# self-distillation run (sd_code_fastdllm_L256_naive_19409652). L=256 already has full data,
# reused via the idempotent skip -- this job effectively only runs 128 and 512.
#SBATCH --job-name=eval_lcb_sd_ck2000_xcanvas
#SBATCH --partition=a100-80g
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
export HF_HUB_OFFLINE=1
export TIKTOKEN_CACHE_DIR="$ARTIFACT_DIR/tiktoken_cache"
export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_livecodebench_sd_ck2000_crosscanvas_eval.sh "${GPU_LIST:-0,1}"
