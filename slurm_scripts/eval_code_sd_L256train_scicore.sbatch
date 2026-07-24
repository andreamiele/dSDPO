#!/bin/bash
# Runs eval/run_code_sd_ckpt_L256train_eval.sh on scicore: HumanEval pass@1 fast_dllm threshold
# sweep (checkpoints 500/1000/1500 x canvases 128/256/512 x thresholds 0.5-0.99 = up to 63 combos)
# for the L=256-trained, pure-naive-SD code checkpoint at
# /scicore/home/rothvo/xu0005/dSDPO/checkpoints/sd_code_fastdllm_L256_naive_18139361.
#
# Idempotent: the script skips any thr dir that already has NUM_GPUS *_generations.json files, so
# if this hits the walltime before finishing all combos, just resubmit -- it picks up where it
# left off (same pattern as the countdown GDSD eval).
#SBATCH --job-name=eval_code_sd_L256train_humaneval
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
# Safe to force offline here (unlike the countdown/gdsd_countdown_llada eval): this exact
# checkpoint was ITSELF trained on scicore from GSAI-ML/LLaDA-8B-Instruct under this same
# HF_HOME (dsdpo_fast_sd_code_L256.sbatch, job 18139361), so the base model is definitely already
# cached here -- skips the huggingface.co HEAD check that can hang on slow network links.
export HF_HUB_OFFLINE=1

bash run_code_sd_ckpt_L256train_eval.sh "${GPU_LIST:-0,1}"
