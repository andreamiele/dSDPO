#!/bin/bash
# Launch DiffusionSDPOReinforceTrainer training (sdpo_reinforce_train.py).
export LOGDIR=${LOGDIR:-checkpoints}
mkdir -p $LOGDIR

DATASET=${DATASET:-gsm8k}
CONFIG=${CONFIG:-slurm_scripts/sdpo_reinforce_gsm8k_fastdllm_L256.yaml}
RUN_PREFIX=${RUN_PREFIX:-sdpo_reinforce_${DATASET}_fastdllm_2gpu}
RUN_NAME=${RUN_PREFIX}_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}
MODEL_PATH=GSAI-ML/LLaDA-8B-Instruct
NUM_ITER=4

MASTER_PORT=${MASTER_PORT:-$(( 10000 + (${SLURM_JOB_ID:-$RANDOM} % 20000) ))}

accelerate launch \
    --config_file accelerate_2gpu.yaml \
    --main_process_port ${MASTER_PORT} sdpo_reinforce_train.py \
    --config $CONFIG \
    --model_path $MODEL_PATH \
    --dataset $DATASET \
    --run_name $RUN_NAME \
    --num_iterations $NUM_ITER \
    --output_dir $LOGDIR/$RUN_NAME
