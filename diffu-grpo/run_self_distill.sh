#!/bin/bash
export LOGDIR=checkpoints
mkdir -p $LOGDIR

DATASET="gsm8k"
RUN_NAME=sd_${DATASET}_jsd_reg_teacher
MODEL_PATH=GSAI-ML/LLaDA-8B-Instruct
NUM_ITER=1 # number of policy gradient inner updates iterations

accelerate launch \
    --config_file accelerate_2gpu.yaml \
    --main_process_port 13379 self_distill_train.py \
    --config slurm_scripts/self_distill_test.yaml \
    --model_path $MODEL_PATH \
    --dataset $DATASET \
    --run_name $RUN_NAME \
    --num_iterations $NUM_ITER \
    --output_dir checkpoints/$RUN_NAME
