#!/bin/bash
# Runs eval/run_humaneval_sd_lengrade_target160_ckpt_L256train_eval.sh on scicore: HumanEval pass@1
# fast_dllm threshold sweep (checkpoints 250/500/.../2000 x canvases 128/256/512 x thresholds
# 0.5-0.99 = up to 168 combos) for the length-graded code checkpoint at
# /scicore/home/rothvo/xu0005/dSDPO/checkpoints/sd_code_fastdllm_L256_lengrade_target160_19562328.
#
# Idempotent: the script skips any thr dir that already has NUM_GPUS *_generations.json files, so
# if this hits the walltime before finishing all combos, just resubmit -- it picks up where it
# left off (same pattern as the naive run's eval_code_sd_L256train_scicore.sbatch).
#SBATCH --job-name=eval_humaneval_sd_lengrade_t160_L256train
#SBATCH --partition=a100
#SBATCH --exclude=sgc02  # job 18336059 crashed here: nvidia-smi showed both GPUs idle
                         # (116MiB/40960MiB, 0% util, Default mode) yet PyTorch's CUDA init
                         # ("torch.Tensor.to") still failed with "device(s) busy or unavailable" --
                         # looks like a node-specific CUDA/driver fault, not resource contention.
                         # Remove this line if/once the node is confirmed fixed.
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
# NOTE: no HF_HUB_OFFLINE here. The base MODEL (GSAI-ML/LLaDA-8B-Instruct) and the
# openai/openai_humaneval DATASET are both already cached under this HF_HOME from the naive run's
# HumanEval eval -- see eval_code_sd_L256train_scicore.sbatch's note if that's no longer true.

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_humaneval_sd_lengrade_target160_ckpt_L256train_eval.sh "${GPU_LIST:-0,1}"
