#!/bin/bash
# Runs eval/run_mbpp_sd_noreward_L256train_eval.sh on scicore: MBPP (sanitized test split)
# pass@1 fast_dllm threshold sweep (checkpoints 500/1000/1500 x canvases 128/256/512 x thresholds
# 0.5-0.99 = up to 63 combos) for the code NO-REWARD ABLATION self-distillation checkpoint at
# /scicore/home/rothvo/xu0005/dSDPO/checkpoints/sd_code_fastdllm_L256_noreward_20599440
# (diffu-grpo/slurm_scripts/self_distill_fastdllm_L256_code_noreward.yaml:
# sd_reward_weighting=false). Single-variable A/B against eval_mbpp_sd_L256train_scicore.sbatch
# (the reward-weighted control).
#
# Idempotent: the script skips any thr dir that already has NUM_GPUS *_generations.json files, so
# if this hits the walltime before finishing all combos, just resubmit -- it picks up where it
# left off (same pattern as the other countdown/code SD evals).
#SBATCH --job-name=eval_mbpp_noreward_L256train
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
# NOTE: no HF_HUB_OFFLINE here. The base MODEL (GSAI-ML/LLaDA-8B-Instruct) is definitely already
# cached (this checkpoint was itself trained from it under this same HF_HOME), but eval.py also
# has to download the mbpp ("sanitized" config) DATASET from the Hub if it isn't already cached
# from the reward-weighted control's own MBPP eval run. Per the identical lesson learned in
# eval_mbpp_sd_L256train_scicore.sbatch, a prior HF_HUB_OFFLINE=1 attempt failed with
# "ConnectionError: ... OfflineModeIsEnabled" on exactly this kind of not-yet-cached dataset load.
# Let this job fetch it if needed; it'll be cached under $HF_HOME after.

# faulthandler: a raw SIGSEGV crashed a countdown eval sbatch once with no Python traceback (see
# eval_countdown_gdsd_sd_L128train_scicore.sbatch); cheap to enable here too so a repeat prints
# the C-level stack instead of silently dying.
export PYTHONFAULTHANDLER=1

# Diagnostic: this job's own view of its GPU allocation, before doing anything else with it.
echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_mbpp_sd_noreward_L256train_eval.sh "${GPU_LIST:-0,1}"
