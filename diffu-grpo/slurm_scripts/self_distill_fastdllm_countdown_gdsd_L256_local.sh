#!/bin/bash
# Local (non-SLURM) launcher for the L=256 countdown GDSD self-distill run. Runs
# self_distill_fastdllm_countdown_gdsd_L256.yaml directly on this machine (2x L40S).
#
# IMPORTANT: this continues training from diffusion-reasoning/gdsd_countdown_llada (the GDSD
# paper's own RL-trained Countdown checkpoint), NOT the raw LLaDA-8B-Instruct that every other
# self-distill run in this repo starts from. run_self_distill.sh's MODEL_PATH default would
# silently train the wrong base model, so this script sets MODEL_PATH explicitly instead of
# chaining through run_self_distill.sh.
#
# Only difference vs self_distill_fastdllm_countdown_gdsd_local.sh (the L=128 run): the yaml's
# max_completion_length is 256 instead of 128 -- see self_distill_fastdllm_countdown_gdsd_L256.yaml
# for why (countdown answers are short, so 128 was already generous; this tests whether the extra
# canvas headroom changes anything). Uses a distinct MASTER_PORT so it can run alongside (or after)
# the L=128 run without a port collision.
#
# Usage:
#   ./self_distill_fastdllm_countdown_gdsd_L256_local.sh [gpu_id,gpu_id]
# Defaults to GPUs 0,1.
set -e
cd "$(dirname "$0")/.."   # -> diffu-grpo/

GPU_LIST=${1:-0,1}
export CUDA_VISIBLE_DEVICES=$GPU_LIST
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=20052

export LOGDIR=checkpoints
mkdir -p "$LOGDIR"

DATASET=countdown
CONFIG=slurm_scripts/self_distill_fastdllm_countdown_gdsd_L256.yaml
RUN_PREFIX=sd_countdown_gdsd_fastdllm_L256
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

echo "Countdown GDSD L=256 SD training ${RUN_NAME} complete. Checkpoints in ${LOGDIR}/${RUN_NAME}/"
