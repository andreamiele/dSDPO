#!/bin/bash
# Local (non-SLURM) launcher for the trust-region raw-reward ablation, ng=4 variant. Runs
# self_distill_fastdllm_L256_math_rawreward_ng4_trustregion.yaml directly on this machine instead
# of submitting to scicore.
#
# Doesn't chain through run_self_distill.sh because that script's MASTER_PORT derivation is
# `10000 + (${SLURM_JOB_ID:-0} % 20000)`, which collapses to a fixed 10000 outside SLURM -- fine
# for one-off runs, but would collide with any other concurrent local accelerate launch. This
# script picks an explicit port instead so it's safe to run alongside other jobs on the same node.
#
# Why ng=4 and not ng=8 (2026-07-20): the ng=8 trust-region run OOM'd partway through on 2x L40S
# (46GB) -- a batch with completion_length near the 256 cap needed an unusually large number of
# fast_dllm denoising steps, and the per-step trajectory-state cache pushed peak memory over the
# edge (see self_distill_trainer.py:958's log_softmax call in the traceback). ng=4
# (per_device_train_batch_size=4, same as 187566's original footprint) is well within the
# confirmed-safe envelope, so this tests trust-region's effect on the compression-without-accuracy
# drift (memory headline points 7/8) without fighting a memory ceiling. To try ng=8 again, use
# self_distill_fastdllm_L256_math_rawreward_ng8_trustregion.yaml (still available) after either
# setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True or halving that yaml's
# per_device_train_batch_size (8->4) with gradient_accumulation_steps doubled (4->8) to compensate.
#
# Usage:
#   ./dsdpo_fast_sd_math_rawreward_L256_ng4_trustregion_local.sh [gpu_id,gpu_id]
# Defaults to GPUs 0,1.
set -e
cd "$(dirname "$0")/.."   # -> diffu-grpo/

GPU_LIST=${1:-0,1}
export CUDA_VISIBLE_DEVICES=$GPU_LIST
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=20041

export LOGDIR=checkpoints
mkdir -p "$LOGDIR"

DATASET=math
CONFIG=slurm_scripts/self_distill_fastdllm_L256_math_rawreward_ng4_trustregion.yaml
RUN_PREFIX=sd_math_fastdllm_L256_rawreward_ng4_trustregion
RUN_NAME=${RUN_PREFIX}_$(date +%Y%m%d_%H%M%S)
MODEL_PATH=GSAI-ML/LLaDA-8B-Instruct
NUM_ITER=${NUM_ITER:-4}

echo "================ Launching $RUN_NAME on GPUs $GPU_LIST (port $MASTER_PORT) ================"
accelerate launch \
    --config_file accelerate_2gpu.yaml \
    --num_processes $NUM_GPUS \
    --main_process_port $MASTER_PORT self_distill_train.py \
    --config $CONFIG \
    --model_path $MODEL_PATH \
    --dataset $DATASET \
    --run_name $RUN_NAME \
    --num_iterations $NUM_ITER \
    --output_dir $LOGDIR/$RUN_NAME

echo "MATH-500 SD training ${RUN_NAME} complete. Checkpoints in ${LOGDIR}/${RUN_NAME}/"
