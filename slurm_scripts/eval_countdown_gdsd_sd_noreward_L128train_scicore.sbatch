#!/bin/bash
# Runs eval/run_countdown_gdsd_sd_noreward_L128train_eval.sh on scicore: fast_dllm threshold sweep
# (checkpoints 500/1000/1500 x canvases 128/256/512 x thresholds 0.5-0.99 = up to 63 combos) for
# the countdown NO-REWARD ABLATION self-distillation checkpoint, L=128-TRAINED variant, at
# /scicore/home/rothvo/xu0005/dSDPO/checkpoints/sd_countdown_gdsd_fastdllm_L128_noreward_20620999
# (diffu-grpo/slurm_scripts/self_distill_fastdllm_countdown_gdsd_L128_noreward.yaml:
# sd_reward_weighting=false). Single-variable A/B against
# eval_countdown_gdsd_sd_L128train_scicore.sbatch (the reward-weighted control), and mirrors
# eval_countdown_gdsd_sd_noreward_L256train_scicore.sbatch's ablation at L=128 instead of L=256.
#
# Idempotent: the script skips any thr dir that already has NUM_GPUS *_generations.json files, so
# if this hits the walltime before finishing all combos, just resubmit the same sbatch -- it picks
# up where it left off (same pattern already used for the other countdown/code SD evals).
#SBATCH --job-name=eval_countdown_noreward_L128train
#SBATCH --partition=a100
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
# NOTE: no HF_HUB_OFFLINE here -- diffusion-reasoning/gdsd_countdown_llada should already be
# cached under this HF_HOME from the training job itself, but leave this unset (rather than =1)
# in case it isn't, same reasoning as eval_countdown_gdsd_sd_L128train_scicore.sbatch.

# Diagnostic: a prior countdown eval job segfaulted (exitcode -11) right after model load, with no
# Python traceback. faulthandler prints the C-level stack at the crash point if it happens again
# (silent/no-op otherwise).
export PYTHONFAULTHANDLER=1

GPU_LIST=${GPU_LIST:-0,1}

bash run_countdown_gdsd_sd_noreward_L128train_eval.sh "$GPU_LIST"
