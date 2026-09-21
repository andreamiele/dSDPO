#!/bin/bash
# Runs eval/run_gsm8k_dparallel_confidence_eval.sh on scicore: dParallel (Zigeng/dParallel-LLaDA-
# 8B-instruct) GSM8K fast_dllm confidence-threshold sweep, cross-canvas (128/256/512 x thresholds
# 0.7/0.8/0.9/0.95 = 12 combos). Companion to eval_gsm8k_dparallel_entropy_scicore.sbatch (native
# entropy decoder) -- same model, same canvases, different decoder, kept as separate jobs so
# either can be resubmitted independently without re-running the other.
#
# Idempotent: the underlying script skips any thr dir that already has NUM_GPUS
# *_generations.json files, so if this hits the walltime before finishing all combos, just
# resubmit -- it picks up where it left off (same pattern as the code/mbpp SD ckpt evals).
#SBATCH --job-name=eval_gsm8k_dparallel_confidence
#SBATCH --partition=a100
#SBATCH --exclude=sgc02  # excluded across other eval jobs on this node after CUDA init failures
                         # (nvidia-smi showed both GPUs idle yet torch.Tensor.to() still failed
                         # with "device(s) busy or unavailable") -- see
                         # eval_humaneval_sd_L256train_scicore.sbatch. Remove once the node is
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
# NOTE: no HF_HUB_OFFLINE here. Zigeng/dParallel-LLaDA-8B-instruct has NOT necessarily been
# cached on scicore before (unlike GSAI-ML/LLaDA-8B-Instruct) -- per the lesson in
# eval_humaneval_baseline_scicore.sbatch, HF_HUB_OFFLINE=1 fails with "ConnectionError: ...
# OfflineModeIsEnabled" on any not-yet-cached model/dataset. Let this job fetch it once; it'll be
# cached under $HF_HOME after.

export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_gsm8k_dparallel_confidence_eval.sh "${GPU_LIST:-0,1}"
