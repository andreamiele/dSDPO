#!/bin/bash
# Runs eval/run_countdown_gdsd_sd_ckpt_L128train_eval.sh on scicore (for when you can't run the
# local-GPU version): fast_dllm threshold sweep (checkpoints 500/1000/1500/2000/2500 x canvases
# 128/256/512 x thresholds 0.5-0.99 = up to 105 combos) for the L=128-trained countdown GDSD SD
# checkpoints. This run (sd_countdown_gdsd_fastdllm_20260821_131637) is a retrain of the earlier
# ..._20260723_212503 run, extended to max_steps=4000 specifically to reach checkpoint-2500 (also
# has 3000/3500/4000 on disk, not swept here -- see the eval script's header).
#
# PRECONDITION: the eval script resolves checkpoints as a path RELATIVE to the eval/ directory
# (../diffu-grpo/checkpoints/$RUN_NAME), so checkpoint-500/1000/1500/2000/2500 must already exist
# under ~/dSDPO/diffu-grpo/checkpoints/$RUN_NAME on scicore. If this run was trained locally
# (matching its own header comment: self_distill_fastdllm_countdown_gdsd_local.sh), copy it over
# first, e.g.:
#   rsync -avz /path/to/local/diffu-grpo/checkpoints/<RUN_NAME> \
#     scicore:~/dSDPO/diffu-grpo/checkpoints/
#
# Idempotent: the script skips any thr dir that already has NUM_GPUS *_generations.json files, so
# if this hits the walltime before finishing all combos, just resubmit the same sbatch -- it picks
# up where it left off (same pattern already used for the ng8-trust-region MATH eval resubmission).
#SBATCH --job-name=eval_countdown_gdsd_sd_L128train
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
# NOTE: no HF_HUB_OFFLINE here -- unlike GSAI-ML/LLaDA-8B-Instruct (already cached from prior
# training jobs), diffusion-reasoning/gdsd_countdown_llada is a new model for this eval and hasn't
# been downloaded into this cache yet. Let this job fetch it once; it'll be cached under $HF_HOME
# for all subsequent runs.

# Diagnostic: a prior run segfaulted (exitcode -11) right after model load, with no Python
# traceback -- a raw SIGSEGV happens in native/compiled code, so Python's own error handling can't
# report where. faulthandler prints the C-level stack at the crash point if it happens again
# (silent/no-op otherwise), pointing at whether it's flash-attention, NCCL, or something else.
export PYTHONFAULTHANDLER=1

# Overridable via env, same as the script's own defaults. GPU_LIST is only used for its comma
# COUNT here (must match --gres=gpu:2 above) -- the script itself detects $SLURM_JOB_ID and skips
# pinning CUDA_VISIBLE_DEVICES under SLURM, inheriting the scheduler's own GPU allocation instead
# (same convention as slurm_scripts/eval_dparallel_sweep.sbatch).
RUN_NAME=${RUN_NAME:-sd_countdown_gdsd_fastdllm_20260821_131637}
GPU_LIST=${GPU_LIST:-0,1}

bash run_countdown_gdsd_sd_ckpt_L128train_eval.sh "$RUN_NAME" "$GPU_LIST"
