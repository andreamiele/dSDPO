#!/bin/bash
export LOGDIR=${LOGDIR:-checkpoints}
mkdir -p $LOGDIR

DATASET="gsm8k"
# Unique per SLURM job (falls back to a timestamp when run outside SLURM)
RUN_NAME=sd_${DATASET}_test_2gpu_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}
MODEL_PATH=GSAI-ML/LLaDA-8B-Instruct
NUM_ITER=4 # number of policy gradient inner updates iterations

# Unique master port per SLURM job so concurrent jobs on the same node
# (delta = single node ivi-cn033) don't collide on the distributed comm port.
MASTER_PORT=$(( 10000 + (${SLURM_JOB_ID:-0} % 20000) ))

accelerate launch \
    --config_file accelerate_2gpu.yaml \
    --main_process_port ${MASTER_PORT} self_distill_train.py \
    --config slurm_scripts/self_distill_test.yaml \
    --model_path $MODEL_PATH \
    --dataset $DATASET \
    --run_name $RUN_NAME \
    --num_iterations $NUM_ITER \
    --output_dir $LOGDIR/$RUN_NAME
