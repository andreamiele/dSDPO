#!/bin/bash
# Local (non-SLURM) launcher for the countdown GDSD self-distill run. Runs
# self_distill_fastdllm_countdown_gdsd.yaml directly on this machine (2x L40S).
#
# IMPORTANT: this continues training from diffusion-reasoning/gdsd_countdown_llada (the GDSD
# paper's own RL-trained Countdown checkpoint), NOT the raw LLaDA-8B-Instruct that every other
# self-distill run in this repo starts from. run_self_distill.sh's MODEL_PATH default would
# silently train the wrong base model, so this script sets MODEL_PATH explicitly instead of
# chaining through run_self_distill.sh.
#
# Goal (see eval/plots_fastdllm_countdown.ipynb): gdsd_countdown_llada's fast_dllm decode only
# reaches 74.6% at NFE~92 (thr=0.99), which is dominated by its own fixed-step low_confidence
# baseline (80.1% at NFE=64, matching the paper's own Countdown@128 number of ~82.4%). SD should
# push accuracy up while pushing NFE below 64, not chase higher raw accuracy -- ~80-85% is this
# checkpoint's own ceiling.
#
# Usage:
#   ./self_distill_fastdllm_countdown_gdsd_local.sh [gpu_id,gpu_id]
# Defaults to GPUs 0,1.
set -e
cd "$(dirname "$0")/.."   # -> diffu-grpo/

GPU_LIST=${1:-0,1}
export CUDA_VISIBLE_DEVICES=$GPU_LIST
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=20051

export LOGDIR=checkpoints
mkdir -p "$LOGDIR"

DATASET=countdown
CONFIG=slurm_scripts/self_distill_fastdllm_countdown_gdsd.yaml
RUN_PREFIX=sd_countdown_gdsd_fastdllm
RUN_NAME=${RUN_PREFIX}_$(date +%Y%m%d_%H%M%S)
MODEL_PATH=diffusion-reasoning/gdsd_countdown_llada   # NOT GSAI-ML/LLaDA-8B-Instruct -- see note above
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

echo "Countdown GDSD SD training ${RUN_NAME} complete. Checkpoints in ${LOGDIR}/${RUN_NAME}/"
