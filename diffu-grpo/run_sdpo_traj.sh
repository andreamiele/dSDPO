#!/bin/bash
# Launch dLLM-trajectory SDPO training (sdpo_traj_train.py). Mirrors run_self_distill.sh.
export LOGDIR=${LOGDIR:-checkpoints}
mkdir -p $LOGDIR

DATASET=${DATASET:-gsm8k}
CONFIG=${CONFIG:-slurm_scripts/sdpo_traj_fastdllm.yaml}
RUN_PREFIX=${RUN_PREFIX:-sdpo_traj_${DATASET}_fastdllm_2gpu}
RUN_NAME=${RUN_PREFIX}_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}
MODEL_PATH=GSAI-ML/LLaDA-8B-Instruct
NUM_ITER=4  # policy-gradient inner update iterations (matches 186544)

# Unique master port per SLURM job so concurrent jobs on ivi-cn033 don't collide. Outside Slurm,
# SLURM_JOB_ID is unset and this used to always fall back to plain 10000 -- colliding with any
# other local run or leftover process on that port. Use $RANDOM as the non-Slurm fallback instead,
# and let MASTER_PORT be set explicitly from the environment to override either case.
MASTER_PORT=${MASTER_PORT:-$(( 10000 + (${SLURM_JOB_ID:-$RANDOM} % 20000) ))}

accelerate launch \
    --config_file accelerate_2gpu.yaml \
    --main_process_port ${MASTER_PORT} sdpo_traj_train.py \
    --config $CONFIG \
    --model_path $MODEL_PATH \
    --dataset $DATASET \
    --run_name $RUN_NAME \
    --num_iterations $NUM_ITER \
    --output_dir $LOGDIR/$RUN_NAME
