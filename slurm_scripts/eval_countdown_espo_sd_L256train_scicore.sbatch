#!/bin/bash
# Runs eval/run_countdown_espo_sd_ckpt_L256train_eval.sh on scicore: fast_dllm threshold sweep
# (checkpoints 500/1000/.../4000 x canvases 128/256/512 x thresholds 0.5-0.9999 = up to 264 combos)
# for the L=256-trained countdown ESPO SD checkpoints (sd_countdown_espo_fastdllm_L256_21967227).
# Thresholds 0.995/0.999/0.9995/0.9999 push toward fully-sequential decoding, to see whether
# accuracy keeps rising toward the ESPO paper's own Countdown numbers (see the eval script's own
# header for the mechanism).
#
# PRECONDITION: the merged ESPO base checkpoint must already exist at
# /scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_countdown_llada (see
# merge_lora_checkpoint.py / slurm_scripts/merge_espo_countdown.sbatch), and the training run's
# checkpoint-500..4000 dirs must exist under ~/dSDPO/diffu-grpo/checkpoints/$RUN_NAME (this is
# already the case here since training itself ran via dsdpo_fast_sd_countdown_espo_L256.sbatch on
# scicore, no transfer needed).
#
# Idempotent: the script skips any thr dir that already has NUM_GPUS *_generations.json files, so
# if this hits the walltime before finishing all combos, just resubmit the same sbatch -- it picks
# up where it left off (same pattern as eval_countdown_gdsd_sd_L128train_scicore.sbatch).
#SBATCH --job-name=eval_countdown_espo_sd_L256train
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
# NOTE: no HF_HUB_OFFLINE here -- the merged ESPO checkpoint is a local path, not a HF repo, so
# nothing needs fetching for --model_path itself; GSAI-ML/LLaDA-8B-Instruct's tokenizer files were
# already folded into the merge and are read straight off disk.

export PYTHONFAULTHANDLER=1

# Overridable via env, same as the script's own defaults. GPU_LIST is only used for its comma
# COUNT here (must match --gres=gpu:2 above) -- the script itself detects $SLURM_JOB_ID and skips
# pinning CUDA_VISIBLE_DEVICES under SLURM, inheriting the scheduler's own GPU allocation instead.
RUN_NAME=${RUN_NAME:-sd_countdown_espo_fastdllm_L256_21967227}
GPU_LIST=${GPU_LIST:-0,1}

bash run_countdown_espo_sd_ckpt_L256train_eval.sh "$RUN_NAME" "$GPU_LIST"
